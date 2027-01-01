#!/usr/bin/env python3
"""Guarded standalone native Cosmos no-motion gate using public-compatible train anchors."""
from __future__ import annotations
import argparse,json,os,sys,threading
from pathlib import Path
import numpy as np
from bimanual_so101.policies import cosmos_recipe as r
from bimanual_so101.policies.cosmos_portable import CosmosBackend,verify_bundle,verified_wire_hello
from bimanual_so101.policies.cosmos_anchor_gate import source_anchors,measure_gate,manifest_sha,ANCHOR_PROTOCOL
from bimanual_so101.policies.policy_wire import PolicyWireClient,PolicyWireServer

def write(p,v):
    with Path(p).open("x") as f:json.dump(v,f,indent=2,allow_nan=False);f.write("\n")

def source_code():
    return {rel:r.sha(r.ROOT/rel) for rel in ("scripts/qualify_cosmos_portable.py","scripts/serve_cosmos_portable.py","scripts/eval_cosmos_portable.py","src/bimanual_so101/policies/cosmos_portable.py","src/bimanual_so101/policies/cosmos_anchor_gate.py","src/bimanual_so101/policies/cosmos_recipe.py","src/bimanual_so101/policies/policy_wire.py","src/bimanual_so101/policies/server_manager.py","src/bimanual_so101/evaluation/runner_v4_1.py","src/bimanual_so101/evaluation/batched_closed_loop_v4.py","src/bimanual_so101/evaluation/eval_semantics.py","src/bimanual_so101/sim/gpu_guard.py","src/bimanual_so101/core/dual_assets.py")}

def make_plan(bundle,dataset,hub):
    files=verify_bundle(bundle)
    anchors=source_anchors(dataset)
    cache=r.verify_cache(hub,full=False)
    return {"schema":"cosmos_portable_training_anchor_plan_v1","anchor_protocol":ANCHOR_PROTOCOL,"recipe_sha256":r.sha(r.RECIPE),"source_code":source_code(),"ema_files":files,"ema_manifest_sha256":manifest_sha(files),"dataset_manifest_sha256":r.recipe()["causal12_derivative_manifest_sha256"],"base_cache":cache,"prompt_sha256":r.recipe()["prompt_sha256_utf8"],"anchors":[x[0] for x in anchors],"no_motion":True,"training_anchors_only":True},anchors

def direct_wire(backend,info,q,rgb):
    prompt=r.recipe()["prompt"];eid=123;epoch=1;t=info["tick"]
    backend.reset(episode_id=eid,reset_epoch=epoch,task_prompt=prompt)
    direct,_=backend.infer_chunk(episode_id=eid,reset_epoch=epoch,control_tick=t,generation_id=0,q_measured_12=q,obs_deployable_36d=None,images=rgb,task_prompt=prompt)
    srv=PolicyWireServer(backend,host="127.0.0.1",port=0,expected_height=480,expected_width=480)
    thread=threading.Thread(target=srv.serve_forever,daemon=True);thread.start()
    try:
        with PolicyWireClient(host="127.0.0.1",port=srv.bound_port,timeout_s=90) as client:
            verified_wire_hello(client,manifest_sha(backend.files),mock=backend.mock)
            client.reset(episode_id=eid,reset_epoch=epoch,task_prompt=prompt)
            out=client.step_obs(episode_id=eid,reset_epoch=epoch,control_tick=t,generation_id=0,q_measured_12=q,obs_deployable_36d=np.zeros(36,np.float32),images=rgb,task_prompt=prompt)
            r.require(out["action_representation"]=="absolute_q_target" and out["relative_action_anchor"]=="none","wire semantics")
            delta=float(np.max(np.abs(out["action_chunk"]-direct)))
            r.require(delta<=1e-6,"native direct/loopback prediction exceeds predeclared tolerance")
            client.reset_batch(episode_ids=[eid,eid+1],reset_epochs=[epoch,epoch],task_prompt=prompt)
            batch=client.step_obs_batch(episode_ids=[eid,eid+1],reset_epochs=[epoch,epoch],control_ticks=[t,t],generation_id=0,q_measured_12=np.stack([q,q]),obs_deployable_36d=np.stack([np.zeros(36,np.float32),np.ones(36,np.float32)]),images={k:np.stack([v,v]) for k,v in rgb.items()},task_prompt=prompt)
            other,_=backend.infer_chunk(episode_id=eid+1,reset_epoch=epoch,control_tick=t,generation_id=0,q_measured_12=q,obs_deployable_36d=None,images=rgb,task_prompt=prompt)
            batch_delta=float(np.max(np.abs(batch["action_chunks"]-np.stack([direct,other]))))
            r.require(batch_delta<=1e-6,"native direct/loopback batch B2 serial parity")
    finally:
        srv.close();thread.join(timeout=5)
    r.require(not thread.is_alive(),"wire thread closed")
    return {"direct_wire_max_abs_rad":delta,"batch_direct_wire_max_abs_rad":batch_delta,"passed":True,"same_backend_same_seed":True,"wire_closed":True}

def worker(bundle,data,hub,out,planfile):
    from bimanual_so101.core.ownership import check_canonical_owner_pid
    owner_ok,owner_diag=check_canonical_owner_pid("COSMOS_PORTABLE_OWNER_PID")
    r.require(os.getenv("CUDA_VISIBLE_DEVICES")=="0" and owner_ok,f"owned worker: {json.dumps(owner_diag,sort_keys=True)}")
    plan,anchors=make_plan(bundle,data,hub);r.require(plan==r.read(planfile),"actual plan binding")
    b=CosmosBackend(bundle,hub,manifest=plan["ema_files"]);prompt=r.recipe()["prompt"]
    out.mkdir(exist_ok=False);proof=direct_wire(b,*[anchors[0][i] for i in (0,1,3)])
    rows=[]
    for i,(info,q,target,rgb) in enumerate(anchors):
        b.reset(episode_id=i,reset_epoch=1,task_prompt=prompt)
        y,meta=b.infer_chunk(episode_id=i,reset_epoch=1,control_tick=info["tick"],generation_id=0,q_measured_12=q,obs_deployable_36d=None,images=rgb,task_prompt=prompt)
        r.require(meta["action_representation"]=="absolute_q_target" and meta["relative_action_anchor"]=="none","actual native action")
        rows.append({"anchor":info,"prediction":y.tolist()})
    gate=measure_gate(rows,anchors);r.require(verify_bundle(bundle)==plan["ema_files"],"EMA bytes unchanged")
    write(out/"worker_result.json",{"schema":"cosmos_portable_no_motion_worker_v1","gpu_inference_executed":True,"load_proof":b.load_proof,"wire":proof,"results":rows,"gate":gate,"physical_actions_applied":0})
    return 0 if gate["passed"] else 4

def validate_qualification(bundle,data,hub,receipt):
    receipt=Path(receipt).resolve();q=r.read(receipt);root=receipt.parent
    r.require(q["schema"]=="cosmos_portable_no_motion_qualification_v1" and q["status"]=="pass" and q["guard"]["status"]=="pass" and q["guard"]["cleanup_completed"] and q["guard"]["post_idle_verified"] and q["physical_actions_applied"]==0,"actual cleaned native no-motion owner")
    pf=root/"plan.json";wf=root/"worker/worker_result.json";r.require(q["plan_sha256"]==r.sha(pf) and q["worker_sha256"]==r.sha(wf),"teacher files changed")
    plan,anchors=make_plan(bundle,data,hub)
    r.require(plan==r.read(pf),"current native source/data/bundle binding")
    w=r.read(wf);r.require(w["schema"]=="cosmos_portable_no_motion_worker_v1" and w["gpu_inference_executed"] and w["load_proof"]["loaded_adapter_tensors"]==229 and w["load_proof"]["cache"]["model_payload_hashed"] and w["wire"]["passed"] and w["wire"]["direct_wire_max_abs_rad"]<=1e-6 and w["wire"]["batch_direct_wire_max_abs_rad"]<=1e-6 and w["wire"]["wire_closed"] and w["physical_actions_applied"]==0,"actual loaded native/wire proof")
    r.require(w["gate"]==measure_gate(w["results"],anchors) and w["gate"]["passed"],"recomputed public training-anchor gate")
    return {"ema_manifest_sha256":plan["ema_manifest_sha256"],"qualification_sha256":r.sha(receipt),"prompt_sha256":plan["prompt_sha256"],"training_anchors_only":True,"native_source_code":plan["source_code"]}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--bundle",type=Path,required=True);p.add_argument("--dataset",type=Path,required=True);p.add_argument("--hub-cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--mode",choices=("plan","verify","execute","_worker"),default="plan");p.add_argument("--approval",type=Path);p.add_argument("--approval-sha");p.add_argument("--explicit-go",action="store_true");p.add_argument("--plan-file",type=Path)
    x=p.parse_args();b,d,h,o=(p.resolve() for p in (x.bundle,x.dataset,x.hub_cache,x.out))
    if x.mode=="_worker":return worker(b,d,h,o,x.plan_file.resolve())
    if x.mode=="verify":
        r.require(os.getenv("CUDA_VISIBLE_DEVICES")=="","CPU proof verification")
        r.require(x.approval and r.sha(x.approval)==x.approval_sha,"exact qualification receipt")
        print(json.dumps(validate_qualification(b,d,h,x.approval),indent=2));return 0
    r.require(not o.exists(),"fresh output")
    plan,_=make_plan(b,d,h)
    if x.mode=="plan":r.require(os.getenv("CUDA_VISIBLE_DEVICES")=="","CPU-only plan");print(json.dumps(plan,indent=2));return 0
    r.require(x.explicit_go and x.approval and r.sha(x.approval)==x.approval_sha and r.read(x.approval)==plan,"actual independently reviewed no-motion plan")
    from bimanual_so101.sim.gpu_guard import run_owned_gpu_subprocess
    o.mkdir(parents=True);pf=o/"plan.json";write(pf,plan)
    cmd=[sys.executable,str(Path(__file__).resolve()),"--bundle",str(b),"--dataset",str(d),"--hub-cache",str(h),"--out",str(o/"worker"),"--mode","_worker","--plan-file",str(pf)]
    guard=run_owned_gpu_subprocess(cmd,wall_s=600,cap_vram_mib=28672,max_idle_vram_mib=4095,min_admission_ram_gib=24,hard_min_ram_gib=6,require_offline=True,require_idle_release=True,owner_pid_env_key="COSMOS_PORTABLE_OWNER_PID",env={"HF_HUB_CACHE":str(h),"OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"1","TOKENIZERS_PARALLELISM":"false"},log_path=o/"worker.log")
    f=o/"worker/worker_result.json";ok=guard["status"]=="pass" and f.is_file() and r.read(f)["gate"]["passed"]
    write(o/"qualification.json",{"schema":"cosmos_portable_no_motion_qualification_v1","status":"pass" if ok else "HOLD","guard":guard,"plan_sha256":r.sha(pf),"worker_sha256":r.sha(f) if f.exists() else None,"physical_actions_applied":0})
    return 0 if ok else 4
if __name__=="__main__":raise SystemExit(main())
