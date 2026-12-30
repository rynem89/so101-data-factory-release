#!/usr/bin/env python3
"""Owner-local exact historical Cosmos evaluation bridge; novel checkpoints HOLD.

Requires externally licensed native Newton v4.1 source and actual no-motion
teacher proof. New candidates are dev4-only; historical result is retrospective.
"""
from __future__ import annotations
import argparse,json,os,sys
from pathlib import Path
from bimanual_so101.policies import cosmos_recipe as r

def write(path,value):
    with Path(path).open("x",encoding="utf8") as f:json.dump(value,f,indent=2,allow_nan=False);f.write("\n")

def verify(native,checkpoint,teacher,stock_server,training_owner=None):
    h=r.recipe()["historical"];native=Path(native).resolve()
    from qualify_cosmos_checkpoint import external
    stock_server=external(native,stock_server)
    for rel,key in (("scripts/eval_hybrid_policy_40seeds_candidate_v4_1.py","native_evaluator_sha256"),("scripts/cosmos_tailcap65_approved_prompt_v1.py","eval_prompt_wrapper_sha256")):
        r.require(r.sha(native/rel)==h[key],f"native source changed: {rel}")
    if training_owner is None:
        r.require(r.sha(teacher)==h["external_teacher_integrity_sha256"],"exact historical hard no-motion teacher required")
        r.require(r.checkpoint_inventory(checkpoint)==h["checkpoint_manifest"],"historical checkpoint mismatch")
    else:
        from qualify_cosmos_checkpoint import make_plan,gate_module
        import numpy as np
        plan=make_plan(native,checkpoint,training_owner,stock_server)
        q=r.read(teacher);wr=teacher.parent/"teacher/teacher_worker_result.json";pf=teacher.parent/"plan.json"
        r.require(q["schema"]=="factory_cosmos_no_motion_qualification_v1" and q["status"]=="pass" and q["guard"]["status"]=="pass" and q["guard"]["cleanup_completed"] and q["guard"]["post_idle_verified"] and q["physical_actions_applied"]==0,"actual no-motion owner release")
        r.require(q["plan_sha256"]==r.sha(pf) and r.read(pf)==plan and q["worker_sha256"]==r.sha(wr) and q["checkpoint_sha256"]==plan["checkpoint_sha256"],"actual teacher proof binding")
        w=r.read(wr);rows=[]
        for i,row in enumerate(plan["rows"]):
            name=f"tailcap65_{i:02d}.json";f=wr.parent/name
            r.require(r.sha(f)==w["rows_sha256"][name],"teacher row hash")
            v=r.read(f);r.require(all(v.get(k)==val for k,val in row.items()),"anchor identity")
            with np.load(Path(row["anchors_dir"])/row["file"]) as z:r.require(np.array_equal(np.asarray(v["target_rad"]),z["action_16"]),"actual source target")
            r.require(v["wire_metadata"]["action_representation"]=="absolute_q_target" and v["wire_metadata"]["relative_action_anchor"]=="none","actual action semantics")
            rows.append(v)
        g=gate_module(native);r.require(w["gate"]==g.evaluate_tailcap65_12anchor_gate(rows,plan["checkpoint_audit"]) and w["gate"]["passed"],"recomputed native hard teacher")
        h={**h,"checkpoint_manifest":plan["checkpoint_sha256"],"external_teacher_integrity_sha256":r.sha(teacher),"native_eval_seeds":r.recipe()["dev4_seeds"]}
    cfg=r.read(Path(checkpoint)/"pretrained_model_ema/config.json")
    r.require(cfg["num_inference_steps"]==30 and cfg["chunk_size"]==16 and cfg["sampler"]=="unipc" and cfg["fps"]==20 and cfg["mode"]=="wam","exact WAM inference recipe")
    return h

def make_args(checkpoint,out,seeds):
    return ["--policy","cosmos3_edge","--policy-path",str(Path(checkpoint).resolve()),"--subfolder","pretrained_model_ema","--render-mode","factory_exact","--n-obs-steps","1","--execution-horizon","8","--inference-micro-batch","1","--eval-seeds",*[str(i) for i in seeds],"--flow-seed","0","--max-total-vram-mib","28672","--max-wall-s",str(3600 if len(seeds)==40 else 900),"--record-traces","--out-dir",str(Path(out).resolve())]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--native-root",type=Path,required=True);p.add_argument("--stock-server",type=Path,required=True,help="Explicit exact stock server path resolved by pinned external gate.");p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--teacher-integrity",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=("plan","native-dry-run","execute"),default="plan");p.add_argument("--explicit-go",action="store_true");p.add_argument("--training-owner",type=Path,help="New candidate owner requires actual independently qualified no-motion receipt; dev4 only.");p.add_argument("--approval",type=Path);p.add_argument("--approval-sha")
    x=p.parse_args();native=x.native_root.resolve();ck=x.checkpoint.resolve();out=x.out.resolve();teacher=x.teacher_integrity.resolve()
    r.require(not out.exists(),"fresh output only")
    h=verify(native,ck,teacher,x.stock_server.resolve(),x.training_owner.resolve() if x.training_owner else None);argv=make_args(ck,out,h["native_eval_seeds"])
    plan={"status":"NEW_COSMOS_DEV4_ONLY_PLAN" if x.training_owner else "EXACT_HISTORICAL_COSMOS_RETROSPECTIVE_PLAN","new_checkpoint_admission":bool(x.training_owner),"historical_ck_manifest":h["checkpoint_manifest"],"teacher_integrity_sha256":h["external_teacher_integrity_sha256"],"native_evaluator_sha256":h["native_evaluator_sha256"],"recipe_sha256":r.sha(r.RECIPE),"external_stock_server_sha256":r.sha(x.stock_server.resolve()),"external_stock_server_path":str(x.stock_server.resolve()),"argv":argv,"prompt_sha256":r.recipe()["prompt_sha256_utf8"]}
    if x.mode=="plan":
        r.require(os.getenv("CUDA_VISIBLE_DEVICES")=="","CPU-only plan");print(json.dumps(plan,indent=2));return 0
    if x.mode=="execute":
        r.require(os.getenv("CUDA_VISIBLE_DEVICES")=="0" and os.getenv("HF_HUB_OFFLINE")=="1" and os.getenv("TRANSFORMERS_OFFLINE")=="1" and x.explicit_go,"explicit local-only physical simulation admission")
        r.require(x.approval and x.approval_sha and r.sha(x.approval)==x.approval_sha and r.read(x.approval)==plan,"independently reviewed exact plan and fresh destination authorization")
    else:r.require(os.getenv("CUDA_VISIBLE_DEVICES")=="","CPU native dry-run")
    # The exact proven native source is an explicit external dependency; never
    # substitute the factory's ACT/Diffusion worker or rewrite its guard.
    os.chdir(native);sys.path.insert(0,str(native/"scripts"))
    import eval_hybrid_policy_40seeds_candidate_v4_1 as base
    import cosmos_tailcap65_approved_prompt_v1 as prompt
    r.require(r.sha(Path(base.__file__))==h["native_evaluator_sha256"] and r.sha(Path(prompt.__file__))==h["eval_prompt_wrapper_sha256"],"actual imported native source identity")
    with prompt.dev4_override(base,r.recipe()["prompt"]):
        if x.training_owner:
            import eval_cosmos_development_probe_v1 as dev
            r.require(r.sha(Path(dev.__file__))==r.recipe()["external_native_sources"]["scripts/eval_cosmos_development_probe_v1.py"],"exact native dev split")
            base.classify_eval_seed=dev.classify
            specs=base._build_mixed_seed_specs(h["native_eval_seeds"])
            r.require([v["seed"] for v in specs]==h["native_eval_seeds"] and [v["randomized"] for v in specs]==[False,False,True,True],"exact fresh dev4")
        rc=base.main(argv+(["--dry-run"] if x.mode=="native-dry-run" else ["--execute","--explicit-go"]))
    if x.mode=="native-dry-run":return int(rc)
    report=out/"eval_seeds_summary.json"
    ok=rc==0 and report.is_file()
    if ok:
        s=r.read(report);ok=s["overall"]["episodes"]==len(h["native_eval_seeds"]) and [v["seed"] for v in s["per_seed"]]==h["native_eval_seeds"]
    write(out/"factory_cosmos_eval_contract.json",{"scope":"new development-only simulation" if x.training_owner else "historical retrospective simulation only","status":"complete" if ok else "HOLD","native_exit":rc,"plan":plan,"actual_summary_sha256":r.sha(report) if report.exists() else None})
    return 0 if ok else 4
if __name__=="__main__":raise SystemExit(main())
