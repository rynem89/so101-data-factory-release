#!/usr/bin/env python3
"""Bounded no-motion native teacher qualification for a new completed rank32 checkpoint.

External owner-private native anchor fixtures and stock server required.
No simulator or physical control. Fresh qualification only, no score.
"""
from __future__ import annotations
import argparse,json,sys,os,importlib.util
from pathlib import Path
from bimanual_so101.policies import cosmos_recipe as r

def write(path,v):
    with Path(path).open("x") as f:json.dump(v,f,indent=2,allow_nan=False);f.write("\n")

def external(native, stock_server):
    conf=r.recipe()
    for rel,d in conf["external_native_sources"].items():r.require(r.sha(native/rel)==d,f"external source changed: {rel}")
    stock_server=Path(stock_server).resolve()
    r.require(stock_server.is_file() and r.sha(stock_server)==conf["external_stock_server_sha256"],"exact explicitly supplied external stock server required")
    # The pinned external gate still defines its actual runtime layout. Validate
    # that layout, never pretend the wrapper can relocate private native code.
    g=gate_module(native)
    actual=(Path(g.LEARNED_ROOT)/"scripts"/"serve_lerobot_policy.py").resolve()
    r.require(actual==stock_server,"supplied stock server is not the exact path resolved by the pinned external gate")
    return stock_server

def verify_new_checkpoint(ck,owner):
    ck=ck.resolve();owner=owner.resolve();o=r.read(owner)
    r.require(o["status"]=="pass" and o["owner"]["status"]=="pass" and o["owner"]["cleanup_completed"] and o["owner"]["post_idle_verified"],"actual completed training owner")
    r.require(ck==owner.parent/"lerobot_run/checkpoints/064000","exact owner final checkpoint")
    m=ck.parents[1]/"factory_cosmos_milestone_32000.json";a=r.read(m)
    r.require(r.sha(m)==o["final_receipt_sha256"] and a["status"]=="complete_native_checkpoint" and a["applied"]==32000 and a["micro"]==64000 and a["draws"]==255997 and a["physical_actions_applied"]==0,"actual milestone clock")
    inv=r.checkpoint_inventory(ck);r.require(inv==a["checkpoint_manifest"],"checkpoint inventory")
    cfg=r.read(ck/"pretrained_model_ema/config.json");ad=r.read(ck/"pretrained_model_ema/adapter_config.json");pre=r.read(ck/"pretrained_model_ema/policy_preprocessor.json")
    r.require(cfg["num_inference_steps"]==30 and cfg["chunk_size"]==16 and cfg["n_obs_steps"]==1 and cfg["sampler"]=="unipc" and cfg["fps"]==20 and cfg["mode"]=="wam" and cfg["use_state"] and list(cfg["action_feature_names"])==list(r.JOINTS) and cfg["normalization_mapping"]=={"VISUAL":"IDENTITY","STATE":"QUANTILES","ACTION":"QUANTILES"},"exact saved native policy")
    r.require(ad["r"]==32 and ad["lora_alpha"]==64 and set(ad["target_modules"])=={"q_proj_gen","k_proj_gen","v_proj_gen","o_proj_gen"} and set(ad["modules_to_save"])=={"action2llm","llm2action","action_modality_embed"},"exact saved adapter")
    idle=[s["config"] for s in pre["steps"] if s["registry_name"]=="cosmos3_idle_frame_processor"];cam=[s["config"] for s in pre["steps"] if s["registry_name"]=="cosmos3_video_canvas_processor"]
    r.require(len(idle)==len(cam)==1 and idle[0]["min_streak"]==18 and idle[0]["idle_state"] is False and cam[0]["camera_keys"]==list(r.CAMERAS),"exact saved processor")
    return inv

def make_plan(native,ck,owner,stock_server):
    stock_server=external(native,stock_server);inv=verify_new_checkpoint(ck,owner)
    rows=[]
    for row in r.recipe()["teacher_anchors"]:
        q={k:v for k,v in row.items() if k not in ("anchors_rel","source_dataset_rel")}; d=native/row["anchors_rel"];f=d/q["file"]
        r.require(r.sha(f)==q["sha256"],"exact anchor bytes");q["anchors_dir"]=str(d)
        if "source_dataset_rel" in row:q["source_dataset"]=str(native/row["source_dataset_rel"])
        rows.append(q)
    return {"schema":"factory_cosmos_no_motion_plan_v1","recipe_sha256":r.sha(r.RECIPE),"owner_sha256":r.sha(owner),"checkpoint_sha256":inv,"checkpoint_audit":{"passed":True,"ema_path":str(ck/"pretrained_model_ema"),"ema_files":{k.removeprefix("pretrained_model_ema/"):v for k,v in inv.items() if k.startswith("pretrained_model_ema/")},"expected_min_streak":18},"prompt":r.recipe()["prompt"],"rows":rows,"physical_actions_applied":0,"external_stock_server_sha256":r.sha(stock_server),"external_stock_server_path":str(stock_server)}

def gate_module(native):
    sys.path[:0]=[str(native/"scripts"),str(native/"src")]
    import probe_cosmos_fixedzero_tailcap65_gate_v1 as g
    r.require(r.sha(Path(g.__file__))==r.recipe()["external_native_sources"]["scripts/probe_cosmos_fixedzero_tailcap65_gate_v1.py"],"actual gate module")
    return g

def worker(native,ck,owner,plan_file,out,stock_server):
    from bimanual_so101.core.ownership import check_canonical_owner_pid
    owner_ok,owner_diag=check_canonical_owner_pid("COSMOS_TEACHER_OWNER_PID")
    r.require(owner_ok and os.getenv("CUDA_VISIBLE_DEVICES")=="0" and os.getenv("HF_HUB_OFFLINE")=="1" and os.getenv("TRANSFORMERS_OFFLINE")=="1",f"owned offline no-motion worker: {json.dumps(owner_diag,sort_keys=True)}")
    r.native_modules();plan=make_plan(native,ck,owner,stock_server);r.require(plan==r.read(plan_file),"same admitted plan")
    g=gate_module(native)
    # Bind the actual imported stock module before invoking the fixed worker.
    sys.path.insert(0,str(stock_server.parent))
    import serve_lerobot_policy as stock
    r.require(Path(stock.__file__).resolve()==stock_server and r.sha(Path(stock.__file__))==r.recipe()["external_stock_server_sha256"],"actual imported stock server identity")
    # Exact source inference implementation from previously successful postreap worker.
    f=native/"outputs/cosmos_rank32_postreap_teacher_cpu_v1_20261229/worker.py"
    spec=importlib.util.spec_from_file_location("factory_external_teacher",f);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    from bimanual_so101.evaluation.vram_guard import query_total_gpu_vram_mib_strict
    class Guard:
        def check_now(self,stage): r.require(query_total_gpu_vram_mib_strict()<=28672,f"VRAM exceeded: {stage}")
    rows=mod.infer(plan,out,Guard())
    result=g.evaluate_tailcap65_12anchor_gate(rows,plan["checkpoint_audit"])
    write(out/"teacher_worker_result.json",{"gate":result,"rows_sha256":{f"tailcap65_{i:02d}.json":r.sha(out/f"tailcap65_{i:02d}.json") for i in range(12)},"physical_actions_applied":0})
    return 0 if result["passed"] else 4

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--native-root",type=Path,required=True);p.add_argument("--stock-server",type=Path,required=True,help="Explicit existing SHA-pinned stock server path required by external native gate.");p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--training-owner",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=("plan","execute","_worker"),default="plan");p.add_argument("--approval",type=Path);p.add_argument("--approval-sha");p.add_argument("--explicit-go",action="store_true");p.add_argument("--plan-file",type=Path)
    x=p.parse_args();n=x.native_root.resolve();c=x.checkpoint.resolve();o=x.training_owner.resolve();out=x.out.resolve()
    stock=x.stock_server.resolve()
    if x.mode=="_worker":return worker(n,c,o,x.plan_file.resolve(),out,stock)
    r.require(not out.exists(),"fresh output")
    plan=make_plan(n,c,o,stock)
    if x.mode=="plan":r.require(os.getenv("CUDA_VISIBLE_DEVICES")=="","CPU-only plan");print(json.dumps(plan,indent=2));return 0
    r.require(x.explicit_go and x.approval and r.sha(x.approval)==x.approval_sha and r.read(x.approval)==plan,"exact independent no-motion approval")
    from bimanual_so101.sim.gpu_guard import run_owned_gpu_subprocess
    out.mkdir();pf=out/"plan.json";write(pf,plan)
    cmd=[sys.executable,str(Path(__file__).resolve()),"--native-root",str(n),"--stock-server",str(stock),"--checkpoint",str(c),"--training-owner",str(o),"--out",str(out/"teacher"),"--mode","_worker","--plan-file",str(pf)]
    guard=run_owned_gpu_subprocess(cmd,wall_s=330,cap_vram_mib=28672,max_idle_vram_mib=4095,min_admission_ram_gib=24,hard_min_ram_gib=6,require_offline=True,require_idle_release=True,owner_pid_env_key="COSMOS_TEACHER_OWNER_PID",log_path=out/"teacher.log")
    f=out/"teacher/teacher_worker_result.json"
    ok=guard["status"]=="pass" and f.is_file() and r.read(f)["gate"]["passed"]
    write(out/"qualification.json",{"schema":"factory_cosmos_no_motion_qualification_v1","status":"pass" if ok else "HOLD","guard":guard,"plan_sha256":r.sha(pf),"worker_sha256":r.sha(f) if f.exists() else None,"checkpoint_sha256":plan["checkpoint_sha256"],"physical_actions_applied":0})
    return 0 if ok else 4
if __name__=="__main__":raise SystemExit(main())
