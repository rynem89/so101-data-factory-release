#!/usr/bin/env python3
"""Self-contained factory Cosmos portable closed-loop evaluator (dev4, dev8, locked40)."""
import argparse,json,os,sys
from pathlib import Path
from bimanual_so101.policies import cosmos_recipe as r
from bimanual_so101.policies.cosmos_portable import verify_bundle
from bimanual_so101.policies.cosmos_anchor_gate import manifest_sha
from bimanual_so101.core.dual_assets import build_asset_contract,dual_asset_contract_digest
from bimanual_so101.policies.server_manager import build_policy_server_command
from qualify_cosmos_portable import source_code

DEV8_SEEDS=[961100,961101,961102,961103,961000,961001,961002,961003]
SPLIT_WALL_S={"dev4":900,"dev8":1800,"locked40":3600}

def resolve_split_seeds(split):
    if split=="dev4":return list(r.recipe()["dev4_seeds"])
    if split=="dev8":return list(DEV8_SEEDS)
    if split=="locked40":return list(r.recipe()["historical"]["native_eval_seeds"])
    raise ValueError(f"Unsupported Cosmos eval split: {split!r}")

OWNER_GUARD={"wall_s":900,"cap_vram_mib":28672,"max_idle_vram_mib":4096,
             "min_admission_ram_gib":16,"hard_min_ram_gib":6}

def write_new(p,v):
    with Path(p).open("x") as f:json.dump(v,f,indent=2,allow_nan=False);f.write("\n")

def finalize_owner(out,plan,guard):
    """Never turn an incomplete/failed child into a passed benchmark."""
    child=out/"child";f=child/"child_completed_pending_owner.json"
    ok=False;error=None
    try:
        pending=r.read(f) if f.is_file() else None
        g_ok=(guard.get("status")=="pass" and guard.get("exit_code")==0 and
              guard.get("cleanup_completed") is True and guard.get("pgid_reaped") is True and
              guard.get("post_idle_verified") is True and guard.get("owner_signal") is None and
              float(guard["after_vram_mib"])<OWNER_GUARD["max_idle_vram_mib"] and
              float(guard["after_host_ram_gib"])>=OWNER_GUARD["min_admission_ram_gib"] and
              float(guard["peak_vram_mib"])<=OWNER_GUARD["cap_vram_mib"] and
              float(guard["min_host_ram_gib"])>=OWNER_GUARD["hard_min_ram_gib"])
        r.require(g_ok and pending is not None,"actual clean external owner and complete child required")
        rr=pending["per_seed"]
        p=child/"partial_receipt.json";j=child/"partial_per_seed_records.jsonl"
        partial=r.read(p);rows=[json.loads(line) for line in j.read_text().splitlines()]
        r.require(pending["external_owner_pending"] is True and pending["post_idle_verified"] is False and not pending["vram_guard"]["breached"] and not partial["vram_guard"]["breached"] and partial["status"]=="in_progress","actual pending nonbreached child")
        expected_n=len(plan["seeds"])
        r.require(len(rr)==len(rows)==expected_n and rr==rows and [x["seed"] for x in rr]==plan["seeds"]==partial["completed_seeds"] and partial["completed_count"]==partial["total_planned"]==expected_n,"complete exact persisted cohort")
        binding=pending["cosmos_portable_binding"]
        r.require(binding["ema_manifest_sha256"]==plan["ema_manifest_sha256"] and binding["qualification_sha256"]==plan["qualification_sha256"] and binding["native_source_code"]==plan["native_source_code"] and pending["dual_asset_contract_digest"]==plan["asset_contract_digest"],"child same qualified model/source/asset")
        summary=dict(pending);summary.update(external_owner_pending=False,post_idle_verified=True,after_vram_mib=guard["after_vram_mib"],after_host_ram_gib=guard["after_host_ram_gib"],post_idle_error=None,external_owner_guard=guard,child_summary_sha256=r.sha(f),partial_rows_sha256=r.sha(j),partial_receipt_sha256=r.sha(p),peak_total_vram_mib=max(pending["peak_total_vram_mib"],guard["peak_vram_mib"]),external_owner_wall_s=guard["wall_s"])
        write_new(out/"eval_seeds_summary.json",summary);ok=True
        try:
            from bimanual_so101.evaluation.studio_record import write_eval_studio_record
            ps=[{"seed":int(s["seed"]),"randomized":bool(s.get("randomized")),"rw_retreat":bool(s.get("real_world_passed") and s.get("retreat_bonus")),"strict1050":bool(s.get("strict_passed")),"pickup":bool((s.get("rw_stages") or {}).get("pickup")),"handover":bool((s.get("rw_stages") or {}).get("handover")),"steps":int(s.get("rw_control_steps") or s.get("control_steps") or 0),"reason":str(s.get("rw_reason") or s.get("strict_failure") or "")} for s in (summary.get("per_seed") or [])]
            write_eval_studio_record(out,policy_type="cosmos3_edge",split=str(plan.get("split","locked40")),checkpoint_dir=None,per_seed=ps,record_videos=str(plan.get("record_videos","none")),latency_ms={"mean_ms":summary.get("infer_ms_mean")} if summary.get("infer_ms_mean") is not None else {},peak_vram_mib=summary.get("peak_total_vram_mib"))
        except Exception:
            pass
    except Exception as exc:error=f"{type(exc).__name__}: {exc}"
    write_new(out/"owner_receipt.json",{"schema":"cosmos_portable_external_dev4_owner_v1","status":"pass" if ok else "HOLD","error":error,"guard":guard,"plan_sha256":r.sha(out/"plan.json"),"child_sha256":r.sha(f) if f.is_file() else None,"final_sha256":r.sha(out/"eval_seeds_summary.json") if ok else None})
    return 0 if ok else 4

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",required=True,type=Path);p.add_argument("--dataset",required=True,type=Path);p.add_argument("--hub-cache",required=True,type=Path);p.add_argument("--lerobot-python",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    p.add_argument("--qualification",type=Path);p.add_argument("--qualification-sha");p.add_argument("--approval",type=Path);p.add_argument("--approval-sha")
    p.add_argument("--split",choices=("dev4","dev8","locked40"),default="dev4")
    p.add_argument("--record-videos",choices=("none","failed","passed","all"),default="none")
    p.add_argument("--num-envs",type=int,default=16)
    p.add_argument("--max-total-vram-mib",type=int,default=28672)
    p.add_argument("--max-idle-vram-mib",type=int,default=4096)
    p.add_argument("--min-admission-ram-gib",type=float,default=16.0)
    p.add_argument("--hard-min-ram-gib",type=float,default=6.0)
    p.add_argument("--robot-usd-path",type=Path);p.add_argument("--analytical-usd-path",type=Path);p.add_argument("--analytical-manifest-path",type=Path);p.add_argument("--analytical-manifest-sha256")
    p.add_argument("--execute",action="store_true");p.add_argument("--explicit-go",action="store_true")
    p.add_argument("--_external_worker",action="store_true",help=argparse.SUPPRESS)
    x=p.parse_args();out=x.out.resolve()
    if x._external_worker:
        from bimanual_so101.core.ownership import check_canonical_owner_pid
        owner_ok,owner_diag=check_canonical_owner_pid("COSMOS_DEV4_OWNER_PID")
        r.require(out.is_dir() and not (out/"child").exists() and owner_ok and (os.name=="nt" or os.getpgrp()==os.getpid()),f"exact externally owned child: {json.dumps(owner_diag,sort_keys=True)}")
    else:r.require(not out.exists(),"fresh eval output")
    bundle=x.bundle.resolve();files=verify_bundle(bundle);digest=manifest_sha(files)
    qsha=r.sha(x.qualification) if x.qualification else None
    if qsha is not None:r.require(qsha==x.qualification_sha,"actual qualification SHA")
    asset_args=(x.robot_usd_path,x.analytical_usd_path,x.analytical_manifest_path,x.analytical_manifest_sha256)
    r.require(not any(asset_args) or all(asset_args),"complete local licensed dual asset contract")
    assets=build_asset_contract(*asset_args) if all(asset_args) else None
    cmd=build_policy_server_command(policy_type="cosmos3_edge",policy_path=bundle,host="127.0.0.1",port=5557,execution_horizon=8,dtype="bfloat16",device="cuda:0",flow_seed=0,lerobot_python=x.lerobot_python,cosmos_hub_cache=x.hub_cache.resolve(),cosmos_manifest_sha=digest)
    bound_source=source_code()
    if x.qualification:
        q=r.read(x.qualification);prior_path=x.qualification.parent/"plan.json"
        r.require(q["status"]=="pass" and r.sha(prior_path)==q["plan_sha256"],"exact completed native qualification plan")
        prior=r.read(prior_path)
        r.require(prior["source_code"]==bound_source and prior["ema_manifest_sha256"]==digest,"exact same native source and EMA as no-motion")
    seeds=resolve_split_seeds(x.split);wall_s=SPLIT_WALL_S[x.split];guard_cfg={**OWNER_GUARD,"wall_s":wall_s,"cap_vram_mib":int(x.max_total_vram_mib),"max_idle_vram_mib":int(x.max_idle_vram_mib),"min_admission_ram_gib":float(x.min_admission_ram_gib),"hard_min_ram_gib":float(x.hard_min_ram_gib)}
    plan={"schema":"cosmos_portable_eval_plan_v2","split":x.split,"num_envs":int(x.num_envs),"record_videos":x.record_videos,"videos_dir":str(out/"videos"),"studio_record_path":str(out/"eval_studio_record.json"),"studio_hint":f"python scripts/factory.py studio --runs-dir {out} --videos-dir {out/'videos'}","external_owner_guard":guard_cfg,"native_source_code":bound_source,"recipe_sha256":r.sha(r.RECIPE),"ema_manifest_sha256":digest,"qualification_sha256":qsha,"asset_contract_digest":dual_asset_contract_digest(assets) if assets else None,"dataset_manifest_sha256":r.recipe()["causal12_derivative_manifest_sha256"],"seeds":seeds,"scope":f"portable Cosmos {x.split} closed-loop evaluation","server_command":cmd,"wall_s":wall_s,"cap_vram_mib":int(x.max_total_vram_mib),"out":str(out)}
    if not x.execute:
        r.require(os.getenv("CUDA_VISIBLE_DEVICES")=="","CPU-only plan")
        print(json.dumps(plan,indent=2));return 0
    r.require(x.explicit_go and assets and qsha and x.approval and r.sha(x.approval)==x.approval_sha and r.read(x.approval)==plan,"exact independently reviewed native no-motion and dual asset plan")
    if not x._external_worker:
        from bimanual_so101.sim.gpu_guard import run_owned_gpu_subprocess
        out.mkdir(parents=True);write_new(out/"plan.json",plan)
        command=[sys.executable,"-B",str(Path(__file__).resolve()),*sys.argv[1:],"--_external_worker"]
        guard=run_owned_gpu_subprocess(command,**guard_cfg,require_offline=True,require_idle_release=True,owner_pid_env_key="COSMOS_DEV4_OWNER_PID",log_path=out/"worker.log")
        return finalize_owner(out,plan,guard)
    r.require(r.read(out/"plan.json")==plan,"same owner plan")
    from bimanual_so101.evaluation.runner_v4_1 import run_closed_loop_eval_v4_1
    result=run_closed_loop_eval_v4_1(policy_type="cosmos3_edge",policy_path=bundle,seeds=seeds,render_mode="factory_exact",num_envs=int(x.num_envs),n_obs_steps=1,execution_horizon=8,flow_seed=0,flow_replicate=0,dtype="bfloat16",max_total_vram_mib=int(x.max_total_vram_mib),max_wall_s=wall_s,out_dir=out/"child",robot_usd_path=x.robot_usd_path,dual_asset_contract=assets,lerobot_python=x.lerobot_python,execute=True,explicit_go=True,cosmos_hub_cache=x.hub_cache,cosmos_dataset=x.dataset,cosmos_qualification=x.qualification,cosmos_qualification_sha=qsha,cosmos_external_owner=True)
    r.require(result.get("external_owner_pending") is True and result.get("post_idle_verified") is False and len(result["per_seed"])==len(seeds) and [v["seed"] for v in result["per_seed"]]==seeds,"actual complete guarded eval cohort only")
    print(json.dumps({k:v for k,v in result.items() if k!="per_seed"},indent=2));return 0
if __name__=="__main__":raise SystemExit(main())
