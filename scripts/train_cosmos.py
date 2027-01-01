#!/usr/bin/env python3
"""Owner-local fresh native Cosmos3-Edge rank32 recipe launcher (default: plan-only).

Why this recipe reaches 29/40 RW1650+retreat on ~256K draws (3.37 passes):
  - ``load_action_modules=false`` freshly trains the 5 SO-101 action projection tensors
    (8.46M params) alongside LoRA r=32, alpha=64 on 112 generation attention projections.
  - ``drop_n_last_frames=65`` removes parked end-of-episode frames so updates stay focused
    on active manipulation, paired with Power-EMA (sigma_rel=0.1) at effective B8 (B4×2).
  - Historical run was segmented; this fresh continuous candidate keeps the exact native
    objective, sampler, and applied-step clocks. New GPU qualification is required.
"""
from __future__ import annotations
import argparse, json, os, sys, math, copy
from pathlib import Path
from bimanual_so101.policies import cosmos_recipe as r

def write(path,value):
    with Path(path).open("x",encoding="utf8") as f:json.dump(value,f,indent=2,allow_nan=False);f.write("\n")

def worker(dataset,hub,out,profile,warm_start_ema:Path|None=None,tail_updates:int=0):
    from bimanual_so101.core.ownership import check_canonical_owner_pid
    owner_ok,owner_diag=check_canonical_owner_pid("COSMOS_FACTORY_OWNER_PID")
    r.require(owner_ok,f"owned worker only: {json.dumps(owner_diag,sort_keys=True)}")
    r.require(os.environ.get("CUDA_VISIBLE_DEVICES")=="0" and os.environ.get("HF_HUB_OFFLINE")=="1" and os.environ.get("TRANSFORMERS_OFFLINE")=="1","offline CUDA owner")
    is_tail=warm_start_ema is not None or int(tail_updates)>0
    if is_tail:
        r.require(warm_start_ema is not None and int(tail_updates)>0,"tail requires --warm-start-ema and positive --tail-updates")
    r.native_modules();r.verify_cache(hub,full=True);r.data_preflight(dataset,full=True,profile=profile)
    import torch
    from lerobot.scripts import lerobot_train as lt
    from lerobot.datasets.sampler import EpisodeAwareSampler
    from lerobot.policies.cosmos3.processor_cosmos3 import Cosmos3IdleFrameProcessorStep
    from accelerate.scheduler import AcceleratedScheduler
    from safetensors.torch import load_file
    from lerobot.utils.utils import flatten_dict
    from lerobot.utils.random_utils import serialize_rng_state
    from lerobot.common import train_utils
    orig={k:getattr(lt,k) for k in ("EpisodeAwareSampler","make_dataloaders","make_pre_post_processors","_preprocess_dataset_batch","update_policy","save_checkpoint","make_optimizer_and_scheduler")}
    orig_rng=train_utils.save_rng_state
    expected_micro=int(tail_updates)*2 if is_tail else r.MICROS
    expected_updates=int(tail_updates) if is_tail else r.UPDATES
    a={"micro":0,"applied":0,"indices":[],"expected":None,"rng":[]}
    prompt=r.recipe()["prompt"]
    def sampler(*args,**kwargs):
        r.require("drop_n_last_frames" in kwargs and kwargs["drop_n_last_frames"]==16 and kwargs.get("drop_n_first_frames",0)==0,"actual native H16 sampler")
        x=EpisodeAwareSampler(*args,**{**kwargs,"drop_n_last_frames":65})
        r.require(len(x)==r.ANCHORS,"native tailcap 65")
        return x
    def loader(*args,**kwargs):
        d,e=orig["make_dataloaders"](*args,**kwargs)
        r.require(d.sampler.state_dict()=={"epoch":0,"start_index":0},"fresh native cursor")
        a["expected"]=r.ordered_batches(d.sampler)
        if not is_tail:
            r.require(sum(map(len,a["expected"]))==r.DRAWS,"native unpadded expected draws")
        return d,e
    def processor(*args,**kwargs):
        pre,post=orig["make_pre_post_processors"](*args,**kwargs)
        idle=[s for s in pre.steps if isinstance(s,Cosmos3IdleFrameProcessorStep)]
        r.require(len(idle)==1,"one native idle processor")
        s=idle[0]
        r.require(s.idle_state is False and s.use_state is True and float(s.fps)==20 and tuple(s.action_feature_names)==r.JOINTS,"actual fixed-zero state")
        s.min_streak=18
        r.require(s.count(torch.zeros((2,16,12)),torch.zeros((2,12)),20.).tolist()==[0,0],"fixed-zero")
        return pre,post
    def prep(batch,*args,**kwargs):
        ids=batch["index"].reshape(-1).cpu().tolist()
        if not is_tail:
            r.require(ids==a["expected"][a["micro"]],"actual native order")
        r.require(tuple(batch["action"].shape[1:])==(16,12) and len(batch["task"])==len(ids),"native action chunk")
        a["indices"].extend(ids)
        return orig["_preprocess_dataset_batch"]({**batch,"task":[prompt]*len(ids)},*args,**kwargs)
    def opt(cfg,policy):
        g,s=orig["make_optimizer_and_scheduler"](cfg,policy)
        if is_tail:
            r.require(all(float(x["weight_decay"])==0 for x in g.param_groups),"exact tail AdamW wd=0")
            r.require(cfg.scheduler.num_warmup_steps==200 and cfg.scheduler.num_decay_steps==max(8000,int(tail_updates)),"exact cosine tail schedule")
        else:
            r.require(len(g.param_groups)==2 and all(float(x["weight_decay"])==0 for x in g.param_groups),"exact AdamW groups")
            r.require(list(s.base_lrs)==[.0005,.00025] and cfg.scheduler.num_warmup_steps==500 and cfg.scheduler.num_decay_steps==31500 and cfg.scheduler.num_stable_steps==0,"exact WSD")
        return g,s
    def update(metrics,policy,batch,optimizer,grad_clip_norm,accelerator,**kw):
        p=r.params(accelerator.unwrap_model(policy,keep_fp32_wrapper=True));s=kw["lr_scheduler"];ema=kw["ema"]
        r.require(isinstance(s,AcceleratedScheduler) and accelerator.num_processes==1 and accelerator.gradient_accumulation_steps==2 and str(accelerator.mixed_precision)=="bf16","native B4x2")
        if not a["micro"]:
            r.require(s.step_with_optimizer is False and ema.num_updates==0 and set(ema.averages)==set(p),"fresh EMA/clock")
            s.step_with_optimizer=True
            a["initial"]={k:v.detach().cpu().float().clone() for k,v in p.items()}
        r.require(s.step_with_optimizer and s.state_dict()["last_epoch"]==a["applied"] and ema.num_updates==a["applied"],"pre applied clock")
        if not is_tail:
            r.require(r.check_lr(s.get_last_lr(),a["applied"]),"pre applied LR")
        res=orig["update_policy"](metrics,policy,batch,optimizer,grad_clip_norm,accelerator,**kw)
        a["micro"]+=1;sync=bool(accelerator.sync_gradients)
        r.require(sync==(a["micro"]%2==0),"actual sync")
        if sync:
            r.require(not accelerator.optimizer_step_was_skipped and math.isfinite(float(metrics.grad_norm.avg)),"finite update");a["applied"]+=1
        r.require(math.isfinite(float(metrics.loss.avg)) and s.state_dict()["last_epoch"]==a["applied"] and ema.num_updates==a["applied"],"actual applied EMA")
        if not is_tail:
            r.require(r.check_lr(s.get_last_lr(),a["applied"]),"actual applied LR")
        return res
    def rng(dest):
        before=serialize_rng_state();orig_rng(dest);saved=load_file(str(dest/"rng_state.safetensors"))
        r.require(set(before)==set(saved) and "torch_cuda_rng_state" in saved and all(torch.equal(v.cpu(),saved[k]) for k,v in before.items()),"actual saved RNG")
        a["rng"]=list(saved)
    def save(**kw):
        n=a["applied"]
        r.require(kw["step"]==a["micro"]==2*n and (n==expected_updates if is_tail else n%4000==0),"exact milestone clock")
        if not is_tail:
            r.require(a["indices"]==[i for row in a["expected"][:a["micro"]] for i in row],"exact milestone order")
        m=r.params(kw["accelerator"].unwrap_model(kw["policy"],keep_fp32_wrapper=True));ema=kw["ema"]
        raw={k:v.detach().cpu().float() for k,v in m.items()};changed={k for k,v in raw.items() if not torch.equal(v,a["initial"][k])};r.require(all(k in changed for k in raw if ".lora_B." in k) and all(any(q in k for k in changed) for q in ("action2llm","llm2action","action_modality_embed")),"actual trained LoRA-B/action heads moved");ev={k:v.detach().cpu().float() for k,v in ema.averages.items()}
        r.require(set(raw)==set(ev) and all(torch.isfinite(v).all() for v in list(raw.values())+list(ev.values())),"finite raw/EMA")
        orig["save_checkpoint"](**kw);ck=kw["checkpoint_dir"]
        for folder,v in (("pretrained_model",raw),("pretrained_model_ema",ev)):
            saved=load_file(str(ck/folder/"adapter_model.safetensors"))
            mapping={k.replace(".lora_A.default.",".lora_A.").replace(".lora_B.default.",".lora_B.").replace(".modules_to_save.default.","."):w for k,w in v.items()}
            r.require(set(saved)==set(mapping) and all(torch.equal(saved[k].float(),w) for k,w in mapping.items()),"exact native serialized adapter")
        st=ck/"training_state";saved=load_file(str(st/"optimizer_state.safetensors"));optim=kw["optimizer"].state_dict();groups=optim.pop("param_groups");flat=flatten_dict(optim)
        r.require(json.loads(json.dumps(groups))==r.read(st/"optimizer_param_groups.json") and set(flat)==set(saved) and all(torch.equal(v.detach().cpu(),saved[k]) for k,v in flat.items()),"exact native Adam")
        r.require(len([k for k in flat if k.endswith("/step")])==229 and all(float(v.item())==n for k,v in flat.items() if k.endswith("/step")),"Adam actual update count")
        es=load_file(str(st/"ema_state.safetensors"))
        r.require(set(es)==set(ev) and all(torch.equal(es[k].float(),w) for k,w in ev.items()),"exact native EMA")
        ts=r.read(st/"training_step.json");sc=r.read(st/"scheduler_state.json")
        r.require(ts["step"]==2*n and ts["batch_size"]==4 and ts["grad_accum_steps"]==2 and sc["last_epoch"]==n and len(a["rng"])==8,"saved native clocks/RNG")
        if not is_tail:
            r.require(r.check_lr(sc["_last_lr"],n),"saved native LR")
        # Sidecar outside checkpoint, so inventory exactly matches native layout.
        write(out/f"factory_cosmos_milestone_{n:05d}.json",{"schema":"factory_cosmos_continuous_milestone_v1","status":"complete_native_checkpoint","applied":n,"micro":2*n,"draws":len(a["indices"]),"indices_sha256":__import__("hashlib").sha256(json.dumps(a["indices"],separators=(",",":")).encode()).hexdigest(),"checkpoint_manifest":r.checkpoint_inventory(ck),"physical_actions_applied":0,"data_profile":profile,"moved_trainable_tensors":len(changed),"warm_start_tail":is_tail})
    lt.EpisodeAwareSampler=sampler;lt.make_dataloaders=loader;lt.make_pre_post_processors=processor;lt._preprocess_dataset_batch=prep;lt.make_optimizer_and_scheduler=opt;lt.update_policy=update;lt.save_checkpoint=save;train_utils.save_rng_state=rng
    try:
        run_argv=tail_argv(dataset,out,warm_start_ema,int(tail_updates),profile) if is_tail else r.argv(dataset,out,profile)
        sys.argv=[sys.argv[0],*run_argv];lt.main()
        r.require(a["micro"]==expected_micro and a["applied"]==expected_updates,"actual full completion")
        if not is_tail:
            r.require(len(a["indices"])==r.DRAWS,"actual full draw count")
    finally:
        for k,v in orig.items():setattr(lt,k,v)
        train_utils.save_rng_state=orig_rng

def tail_argv(dataset: Path, out: Path, warm_start_ema: Path, tail_updates: int, profile: str = "causal12") -> list[str]:
    """Exact verified 32K->36K low-LR cosine tail continuation flags for LeRobot v0.7.1.

    Uses ``--policy.path=<warm_start_ema>`` (loading existing PEFT adapter + action modules
    via ``PeftModel.from_pretrained(..., is_trainable=True)`` without resetting weights)
    and runs inside ``worker()`` so all three patches remain active:
      1. ``drop_n_last_frames=65``
      2. ``Cosmos3IdleFrameProcessorStep.min_streak=18``
      3. runtime prompt override (SHA ``5ee9de4a...``)
    """
    r.require(tail_updates > 0 and tail_updates % 500 == 0, "tail_updates must be a positive multiple of 500")
    micro = int(tail_updates) * 2
    decay_steps = max(8000, int(tail_updates))
    return [
        f"--policy.path={warm_start_ema.resolve()}",
        "--policy.push_to_hub=false",
        "--dataset.repo_id=local/hybrid_clean100_normal",
        f"--dataset.root={dataset.resolve()}",
        "--dataset.video_backend=pyav",
        "--batch_size=4",
        "--accelerator.gradient_accumulation.steps=2",
        "--accelerator.mixed_precision=bf16",
        "--num_workers=2",
        "--prefetch_factor=1",
        f"--steps={micro}",
        "--log_freq=100",
        f"--save_freq={micro}",
        "--save_checkpoint=true",
        "--use_policy_training_preset=false",
        "--optimizer.type=adamw",
        "--optimizer.lr=5e-5",
        "--optimizer.betas=[0.9,0.99]",
        "--optimizer.weight_decay=0.0",
        "--optimizer.grad_clip_norm=1.0",
        "--scheduler.type=cosine_decay_with_warmup",
        "--scheduler.num_warmup_steps=200",
        f"--scheduler.num_decay_steps={decay_steps}",
        "--scheduler.peak_lr=5e-5",
        "--scheduler.decay_lr=2.5e-6",
        "--ema.type=power",
        "--ema.sigma_rel=0.1",
        "--trackio.enable=false",
        f"--output_dir={out.resolve()}",
    ]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True);p.add_argument("--hub-cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--data-profile",choices=("historical","causal12"),default="causal12");p.add_argument("--mode",choices=("plan","cpu-preflight","execute","_worker"),default="plan")
    p.add_argument("--warm-start-ema",type=Path,default=None,help="Optional verified EMA adapter dir (e.g. 064000/pretrained_model_ema) for low-LR cosine tail continuation.")
    p.add_argument("--tail-updates",type=int,default=0,help="Applied optimizer updates for --warm-start-ema tail continuation (e.g. 4000 for 32K->36K).")
    p.add_argument("--cpu-receipt",type=Path);p.add_argument("--cpu-receipt-sha");p.add_argument("--explicit-go",action="store_true");p.add_argument("--wall-s",type=int,default=28800)
    x=p.parse_args();dataset=x.dataset.resolve();hub=x.hub_cache.resolve();out=x.out.resolve()
    is_tail=x.warm_start_ema is not None or int(x.tail_updates)>0
    if is_tail:
        r.require(x.warm_start_ema is not None and int(x.tail_updates)>0,"--warm-start-ema and positive --tail-updates must be provided together")
        warm_ema=x.warm_start_ema.resolve()
        r.require((warm_ema/"adapter_model.safetensors").is_file() and (warm_ema/"adapter_config.json").is_file(),"--warm-start-ema missing adapter_model.safetensors or adapter_config.json")
        if x.mode=="_worker":
            worker(dataset,hub,out,x.data_profile,warm_start_ema=warm_ema,tail_updates=int(x.tail_updates));return 0
        r.require(not out.exists(),"fresh output only")
        t_argv=tail_argv(dataset,out/"lerobot_run",warm_ema,int(x.tail_updates),x.data_profile)
        plan={
            "recipe_sha256":r.sha(r.RECIPE),
            "mode":"warm_start_tail_continuation",
            "warm_start_ema_dir":str(warm_ema),
            "warm_start_adapter_sha256":r.sha(warm_ema/"adapter_model.safetensors"),
            "native_argv":t_argv,
            "data_profile":x.data_profile,
            "tail_applied_updates":int(x.tail_updates),
            "tail_micro_steps":int(x.tail_updates)*2,
            "peak_lr":5e-5,
            "decay_lr":2.5e-6,
            "num_warmup_steps":200,
            "num_decay_steps":max(8000,int(x.tail_updates)),
            "ema_type":"power",
            "ema_sigma_rel":0.1,
            "effective_batch":8,
            "worker_patches_active":["drop_n_last_frames=65","idle_processor.min_streak=18","runtime_prompt_override_5ee9de4a"],
            "native_training_candidate":True,
            "fresh_continuous_not_segmented":False,
            "physical_execution":False,
        }
        if x.mode=="plan":print(json.dumps(plan,indent=2));return 0
        if x.mode=="cpu-preflight":
            r.require(x.cpu_receipt and not x.cpu_receipt.exists(),"fresh CPU receipt")
            proof=r.preflight_cpu(dataset,hub,x.data_profile);write(x.cpu_receipt,{"plan":plan,"proof":proof});print(json.dumps(proof,indent=2));return 0
        r.require(x.explicit_go and x.cpu_receipt and x.cpu_receipt_sha and r.sha(x.cpu_receipt)==x.cpu_receipt_sha,"actual separately reviewed CPU proof")
        prior=r.read(x.cpu_receipt);r.require(prior["plan"]==plan and prior["proof"]["status"]=="CPU_NATIVE_RECIPE_PASS","CPU proof plan binding")
        r.require(1<=x.wall_s<=43200,"bounded training wall")
        from bimanual_so101.sim.gpu_guard import run_owned_gpu_subprocess
        out.mkdir(parents=True,exist_ok=False)
        cmd=[sys.executable,str(Path(__file__).resolve()),"--dataset",str(dataset),"--hub-cache",str(hub),"--out",str(out/"lerobot_run"),"--data-profile",x.data_profile,"--warm-start-ema",str(warm_ema),"--tail-updates",str(int(x.tail_updates)),"--mode","_worker"]
        result=run_owned_gpu_subprocess(cmd,wall_s=x.wall_s,cap_vram_mib=28672,max_idle_vram_mib=4095,min_admission_ram_gib=24,hard_min_ram_gib=6,require_offline=True,require_idle_release=True,owner_pid_env_key="COSMOS_FACTORY_OWNER_PID",env={"HF_HUB_CACHE":str(hub),"LEROBOT_ALLOW_ACCELERATE_ENV":"1","TOKENIZERS_PARALLELISM":"false","LEROBOT_VIDEO_DECODER_CACHE_SIZE":"16","OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"1"},log_path=out/"worker.log")
        final=out/"lerobot_run"/f"factory_cosmos_milestone_{int(x.tail_updates):05d}.json"
        ok=result["status"]=="pass" and final.is_file() and r.read(final)["applied"]==int(x.tail_updates)
        write(out/"factory_cosmos_tail_owner_receipt.json",{"status":"pass" if ok else "HOLD","owner":result,"plan":plan,"final_receipt_sha256":r.sha(final) if final.exists() else None,"gpu_qualification_new":True,"task_score":None})
        return 0 if ok else 4
    if x.mode=="_worker":worker(dataset,hub,out,x.data_profile);return 0
    r.require(not out.exists(),"fresh output only")
    plan={"recipe_sha256":r.sha(r.RECIPE),"native_argv":r.argv(dataset,out/"lerobot_run",x.data_profile),"data_profile":x.data_profile,"expected_draws":r.DRAWS,"eligible":r.ANCHORS,"micro":r.MICROS,"applied":r.UPDATES,"native_training_candidate":True,"fresh_continuous_not_segmented":True,"physical_execution":False}
    if x.mode=="plan":print(json.dumps(plan,indent=2));return 0
    if x.mode=="cpu-preflight":
        r.require(x.cpu_receipt and not x.cpu_receipt.exists(),"fresh CPU receipt")
        proof=r.preflight_cpu(dataset,hub,x.data_profile);write(x.cpu_receipt,{"plan":plan,"proof":proof});print(json.dumps(proof,indent=2));return 0
    r.require(x.explicit_go and x.cpu_receipt and x.cpu_receipt_sha and r.sha(x.cpu_receipt)==x.cpu_receipt_sha,"actual separately reviewed CPU proof")
    prior=r.read(x.cpu_receipt);r.require(prior["plan"]==plan and prior["proof"]["status"]=="CPU_NATIVE_RECIPE_PASS","CPU proof plan binding")
    r.require(1<=x.wall_s<=43200,"bounded training wall")
    from bimanual_so101.sim.gpu_guard import run_owned_gpu_subprocess
    out.mkdir(parents=True,exist_ok=False)
    cmd=[sys.executable,str(Path(__file__).resolve()),"--dataset",str(dataset),"--hub-cache",str(hub),"--out",str(out/"lerobot_run"),"--data-profile",x.data_profile,"--mode","_worker"]
    result=run_owned_gpu_subprocess(cmd,wall_s=x.wall_s,cap_vram_mib=28672,max_idle_vram_mib=4095,min_admission_ram_gib=24,hard_min_ram_gib=6,require_offline=True,require_idle_release=True,owner_pid_env_key="COSMOS_FACTORY_OWNER_PID",env={"HF_HUB_CACHE":str(hub),"LEROBOT_ALLOW_ACCELERATE_ENV":"1","TOKENIZERS_PARALLELISM":"false","LEROBOT_VIDEO_DECODER_CACHE_SIZE":"16","OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"1"},log_path=out/"worker.log")
    final=out/"lerobot_run"/"factory_cosmos_milestone_32000.json"
    ok=result["status"]=="pass" and final.is_file() and r.read(final)["draws"]==r.DRAWS
    write(out/"factory_cosmos_owner_receipt.json",{"status":"pass" if ok else "HOLD","owner":result,"plan":plan,"final_receipt_sha256":r.sha(final) if final.exists() else None,"gpu_qualification_new":True,"task_score":None})
    return 0 if ok else 4
if __name__=="__main__":raise SystemExit(main())
