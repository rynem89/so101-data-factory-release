#!/usr/bin/env python3
"""Generic fresh factory native Cosmos rank32 recipe candidate. Separate exact reference remains unchanged.

Historical run was segmented; this portable fresh continuous candidate retains native
objective, sampler and applied clocks. New GPU qualification is required.
"""
from __future__ import annotations
import argparse, json, os, sys, math, copy
from pathlib import Path
from bimanual_so101.policies import cosmos_recipe as r
from bimanual_so101.policies import cosmos_custom as c
from bimanual_so101.data.dataset_manifest import verify_generic_manifest

def write(path,value):
    with Path(path).open("x",encoding="utf8") as f:json.dump(value,f,indent=2,allow_nan=False);f.write("\n")

def worker(dataset,hub,out,manifest,manifest_sha,updates,save_every,receipt,receipt_sha):
    from bimanual_so101.core.ownership import check_canonical_owner_pid
    owner_ok,owner_diag=check_canonical_owner_pid("COSMOS_FACTORY_OWNER_PID")
    r.require(owner_ok,f"owned worker only: {json.dumps(owner_diag,sort_keys=True)}")
    r.require(os.environ.get("CUDA_VISIBLE_DEVICES")=="0" and os.environ.get("HF_HUB_OFFLINE")=="1" and os.environ.get("TRANSFORMERS_OFFLINE")=="1","offline CUDA owner")
    r.require(r.sha(receipt)==receipt_sha,"worker pinned CPU receipt")
    plan,row_tasks,expected_rows=c.custom_plan(dataset,manifest,manifest_sha,out,updates,save_every,cpu_only=False)
    r.require(r.read(receipt)["plan"]==plan and r.read(receipt)["proof"]["status"]=="CPU_NATIVE_CUSTOM_RECIPE_PASS","owned data/sampler/recipe source drift")
    r.native_modules();r.verify_cache(hub,full=True)
    import torch
    from lerobot.scripts import lerobot_train as lt
    from lerobot.datasets.sampler import EpisodeAwareSampler
    from lerobot.policies.cosmos3.processor_cosmos3 import Cosmos3IdleFrameProcessorStep
    from accelerate.scheduler import AcceleratedScheduler
    from safetensors.torch import load_file
    from lerobot.utils.utils import flatten_dict
    from lerobot.utils.random_utils import serialize_rng_state
    from lerobot.common import train_utils
    orig={k:getattr(lt,k) for k in ("EpisodeAwareSampler","make_dataloaders","make_policy","make_pre_post_processors","_preprocess_dataset_batch","update_policy","save_checkpoint","make_optimizer_and_scheduler")}
    orig_rng=train_utils.save_rng_state
    a={"micro":0,"applied":0,"indices":[],"expected":None,"rng":[]}
    profile="custom_factory"
    def sampler(*args,**kwargs):
        r.require("drop_n_last_frames" in kwargs and kwargs["drop_n_last_frames"]==16 and kwargs.get("drop_n_first_frames",0)==0,"actual native H16 sampler")
        x=EpisodeAwareSampler(*args,**{**kwargs,"drop_n_last_frames":65})
        r.require(len(x)==plan["eligible"],"native tailcap 65")
        return x
    def loader(*args,**kwargs):
        d,e=orig["make_dataloaders"](*args,**kwargs)
        r.require(d.sampler.state_dict()=={"epoch":0,"start_index":0},"fresh native cursor")
        a["expected"]=r.ordered_batches(d.sampler,total=plan["micro"])
        r.require(a["expected"]==expected_rows and sum(map(len,a["expected"]))==plan["expected_draws"],"native unpadded expected draws")
        return d,e
    def make_policy(*args,**kwargs):
        r.require(not args and "ds_meta" in kwargs,"explicit native metadata")
        kwargs=dict(kwargs);kwargs["ds_meta"]=c.projected_meta(kwargs["ds_meta"]);model=orig["make_policy"](**kwargs);c.validate_config(model.config);return model
    def processor(*args,**kwargs):
        c.validate_config(kwargs["policy_cfg"]);pre,post=orig["make_pre_post_processors"](*args,**c.filtered_processor_kwargs(kwargs))
        idle=[s for s in pre.steps if isinstance(s,Cosmos3IdleFrameProcessorStep)]
        r.require(len(idle)==1,"one native idle processor")
        s=idle[0]
        r.require(s.idle_state is False and s.use_state is True and float(s.fps)==20 and tuple(s.action_feature_names)==r.JOINTS,"actual fixed-zero state")
        s.min_streak=18
        r.require(s.count(torch.zeros((2,16,12)),torch.zeros((2,12)),20.).tolist()==[0,0],"fixed-zero")
        return pre,post
    def prep(batch,*args,**kwargs):
        ids=batch["index"].reshape(-1).cpu().tolist()
        r.require(ids==a["expected"][a["micro"]],"actual native order")
        r.require(tuple(batch["action"].shape[1:])==(16,12) and len(batch["task"])==len(ids),"native action chunk")
        a["indices"].extend(ids)
        return orig["_preprocess_dataset_batch"](c.project_batch(batch,row_tasks),*args,**kwargs)
    def opt(cfg,policy):
        g,s=orig["make_optimizer_and_scheduler"](cfg,policy)
        r.require(len(g.param_groups)==2 and all(float(x["weight_decay"])==0 for x in g.param_groups),"exact AdamW groups")
        r.require(list(s.base_lrs)==[.0005,.00025] and cfg.scheduler.num_warmup_steps==500 and cfg.scheduler.num_decay_steps==updates-500 and cfg.scheduler.num_stable_steps==0,"exact WSD")
        return g,s
    def update(metrics,policy,batch,optimizer,grad_clip_norm,accelerator,**kw):
        p=r.params(accelerator.unwrap_model(policy,keep_fp32_wrapper=True));s=kw["lr_scheduler"];ema=kw["ema"]
        r.require(isinstance(s,AcceleratedScheduler) and accelerator.num_processes==1 and accelerator.gradient_accumulation_steps==2 and str(accelerator.mixed_precision)=="bf16","native B4x2")
        if not a["micro"]:
            r.require(s.step_with_optimizer is False and ema.num_updates==0 and set(ema.averages)==set(p),"fresh EMA/clock")
            s.step_with_optimizer=True
            a["initial"]={k:v.detach().cpu().float().clone() for k,v in p.items()}
        r.require(s.step_with_optimizer and s.state_dict()["last_epoch"]==a["applied"] and ema.num_updates==a["applied"] and c.check_lr(s.get_last_lr(),a["applied"],updates),"pre applied clock")
        res=orig["update_policy"](metrics,policy,batch,optimizer,grad_clip_norm,accelerator,**kw)
        a["micro"]+=1;sync=bool(accelerator.sync_gradients)
        r.require(sync==(a["micro"]%2==0),"actual sync")
        if sync:
            r.require(not accelerator.optimizer_step_was_skipped and math.isfinite(float(metrics.grad_norm.avg)),"finite update");a["applied"]+=1
        r.require(math.isfinite(float(metrics.loss.avg)) and s.state_dict()["last_epoch"]==a["applied"] and ema.num_updates==a["applied"] and c.check_lr(s.get_last_lr(),a["applied"],updates),"actual applied LR/EMA")
        return res
    def rng(dest):
        before=serialize_rng_state();orig_rng(dest);saved=load_file(str(dest/"rng_state.safetensors"))
        r.require(set(before)==set(saved) and "torch_cuda_rng_state" in saved and all(torch.equal(v.cpu(),saved[k]) for k,v in before.items()),"actual saved RNG")
        a["rng"]=list(saved)
    def save(**kw):
        n=a["applied"]
        r.require(kw["step"]==a["micro"]==2*n and n%save_every==0 and a["indices"]==[i for row in a["expected"][:a["micro"]] for i in row],"exact milestone clock/order")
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
        r.require(ts["step"]==2*n and ts["batch_size"]==4 and ts["grad_accum_steps"]==2 and sc["last_epoch"]==n and c.check_lr(sc["_last_lr"],n,updates) and len(a["rng"])==8,"saved native clocks/RNG")
        # Sidecar outside checkpoint, so inventory exactly matches native layout.
        write(out/f"factory_cosmos_milestone_{n:05d}.json",{"schema":"factory_cosmos_continuous_milestone_v1","status":"complete_native_checkpoint","applied":n,"micro":2*n,"draws":len(a["indices"]),"indices_sha256":__import__("hashlib").sha256(json.dumps(a["indices"],separators=(",",":")).encode()).hexdigest(),"checkpoint_manifest":r.checkpoint_inventory(ck),"physical_actions_applied":0,"data_profile":profile,"source_manifest_sha256":manifest_sha,"custom_plan_sha256":c.digest(plan),"moved_trainable_tensors":len(changed)})
    lt.EpisodeAwareSampler=sampler;lt.make_dataloaders=loader;lt.make_policy=make_policy;lt.make_pre_post_processors=processor;lt._preprocess_dataset_batch=prep;lt.make_optimizer_and_scheduler=opt;lt.update_policy=update;lt.save_checkpoint=save;train_utils.save_rng_state=rng
    try:
        sys.argv=[sys.argv[0],*c.custom_argv(dataset,out,updates,save_every)];lt.main()
        r.require(a["micro"]==plan["micro"] and a["applied"]==updates and len(a["indices"])==plan["expected_draws"],"actual full completion")
    finally:
        for k,v in orig.items():setattr(lt,k,v)
        train_utils.save_rng_state=orig_rng

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--manifest-sha',required=True);p.add_argument('--hub-cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--updates',type=int,required=True);p.add_argument('--save-every-applied',type=int,required=True);p.add_argument('--mode',choices=('plan','cpu-preflight','execute','_worker'),default='plan');p.add_argument('--cpu-receipt',type=Path);p.add_argument('--cpu-receipt-sha');p.add_argument('--explicit-go',action='store_true');p.add_argument('--wall-s',type=int,default=28800);x=p.parse_args()
    ds=x.dataset.absolute();mf=x.manifest.absolute();r.require(ds.resolve()==ds and mf.resolve()==mf,'real canonical source paths');hub=x.hub_cache.resolve();out=x.out.resolve();u=x.updates;s=x.save_every_applied
    if x.mode=='_worker':worker(ds,hub,out,mf,x.manifest_sha,u,s,x.cpu_receipt,x.cpu_receipt_sha);return 0
    r.require(not out.exists(),'fresh run directory')
    if x.mode in ('plan','cpu-preflight'):
        plan,row_tasks,rows=c.custom_plan(ds,mf,x.manifest_sha,out/'lerobot_run',u,s)
        if x.mode=='plan':print(json.dumps(plan,indent=2));return 0
        r.require(x.cpu_receipt and not x.cpu_receipt.exists(),'fresh CPU receipt');proof=c.cpu_native_proof(ds,hub,plan,row_tasks,rows);write(x.cpu_receipt,{'plan':plan,'proof':proof});print(json.dumps(proof,indent=2));return 0
    r.require(x.explicit_go and x.cpu_receipt and x.cpu_receipt_sha and r.sha(x.cpu_receipt)==x.cpu_receipt_sha,'separately reviewed CPU proof')
    prior=r.read(x.cpu_receipt);plan=prior['plan'];r.require(prior['proof']['status']=='CPU_NATIVE_CUSTOM_RECIPE_PASS' and plan['native_argv']==c.custom_argv(ds,out/'lerobot_run',u,s) and plan['source_manifest_path']==str(mf) and plan['source_data_freeze']['manifest']['manifest_sha256']==x.manifest_sha,'CPU plan/CLI binding')
    r.require(verify_generic_manifest(ds,mf,x.manifest_sha)==plan['source_data_freeze']['manifest'],'actual dataset manifest recheck at owner');r.require(1<=x.wall_s<=43200,'bounded owner')
    from bimanual_so101.sim.gpu_guard import run_owned_gpu_subprocess
    out.mkdir(parents=True,exist_ok=False);cmd=[sys.executable,str(Path(__file__).resolve()),'--dataset',str(ds),'--manifest',str(mf),'--manifest-sha',x.manifest_sha,'--hub-cache',str(hub),'--out',str(out/'lerobot_run'),'--updates',str(u),'--save-every-applied',str(s),'--cpu-receipt',str(x.cpu_receipt.resolve()),'--cpu-receipt-sha',x.cpu_receipt_sha,'--mode','_worker']
    result=run_owned_gpu_subprocess(cmd,wall_s=x.wall_s,cap_vram_mib=28672,max_idle_vram_mib=4095,min_admission_ram_gib=24,hard_min_ram_gib=6,require_offline=True,require_idle_release=True,owner_pid_env_key='COSMOS_FACTORY_OWNER_PID',env={'HF_HUB_CACHE':str(hub),'LEROBOT_ALLOW_ACCELERATE_ENV':'1','TOKENIZERS_PARALLELISM':'false','LEROBOT_VIDEO_DECODER_CACHE_SIZE':'16','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1'},log_path=out/'worker.log')
    final=out/'lerobot_run'/f'factory_cosmos_milestone_{u:05d}.json';ok=result['status']=='pass' and final.is_file() and r.read(final)['draws']==plan['expected_draws'] and r.read(final)['custom_plan_sha256']==c.digest(plan)
    write(out/'factory_cosmos_owner_receipt.json',{'status':'pass' if ok else 'HOLD','owner':result,'plan':plan,'final_receipt_sha256':r.sha(final) if final.exists() else None,'task_score':None,'reference_comparable':False});return 0 if ok else 4
if __name__=='__main__':raise SystemExit(main())
