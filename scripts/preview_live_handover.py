#!/usr/bin/env python3
"""Standalone bounded actual guarded one-handover native moving GUI diagnostic."""
import argparse,json,hashlib,os,sys
from pathlib import Path
import numpy as np
from bimanual_so101.factory.profiles import validate_stage1_cert_gate
from bimanual_so101.core.dual_assets import verify_asset_contract
from bimanual_so101.sim.live_handover_viewer import LiveHandoverViewer,need
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write_new(p,v):
    with Path(p).open("x") as f:json.dump(v,f,indent=2,allow_nan=False);f.write("\n")
def source(owner,owner_sha):
    owner=owner.resolve();need(sha(owner)==owner_sha,"exact previous owner receipt")
    o=read(owner);a=o["artifacts"];sp=Path(a["stage1_worker_spec_path"]).resolve();rp=Path(a["stage1_receipt_path"]).resolve()
    need(sp.parent==owner.parent and rp.parent.parent==owner.parent and sha(sp)==a["stage1_worker_spec_sha256"] and sha(rp)==a["stage1_receipt_sha256"],"exact previous worker/receipt paths and bytes")
    spec=read(sp);rec=read(rp);g=o["stages"]["stage1"]
    need(o["status"]=="pass" and g["status"]=="pass" and g["exit_code"]==0 and g["cleanup_completed"] and g["pgid_reaped"] and g["post_idle_verified"],"actual prior clean native owner")
    need(spec["task_id"]=="cube_handover_v1" and spec["num_envs"]==1 and len(spec["planned_cases"])==1 and rec["accepted_count"]==rec["attempted_count"]==1,"previous exact singleton native handover")
    case=spec["planned_cases"][0];cert=rec["certified_records"][0];row=rec["ledger"][0]
    need(case["seed"]==cert["seed"]==row["seed"] and row["strict_passed"] and row["relaxed_passed"] and row["guard_failure"] is None and case["cpu_gates_passed"] and not case["dart_enabled"],"actual old accepted seed/guards")
    p=Path(case["npz_path"]);c=Path(cert["cert_npz_path"]);need(p.is_file() and p.resolve().is_relative_to(owner.parent) and c.resolve().is_relative_to(owner.parent) and sha(c)==cert["cert_npz_sha256"],"previous exact plan+cert")
    with np.load(p,allow_pickle=False) as a1,np.load(c,allow_pickle=False) as a2:
        actions=a1["joint_targets_12d"];need(actions.shape==(cert["steps_executed"],12) and np.array_equal(actions,a2["requested_actions_12"]) and np.array_equal(actions,a2["applied_targets_12"]),"previous source exact executed target labels")
    assets=verify_asset_contract(spec["dual_asset_contract"],spec["robot_usd_path"])
    gate=validate_stage1_cert_gate(rp,expected_task_id="cube_handover_v1",expected_receipt_sha256=sha(rp),expected_run_request_digest=spec["run_request_digest"],expected_job_identity_digest=spec["job_identity_digest"],expected_profile_id=spec["profile_id"],robot_usd_path=spec["robot_usd_path"],owner_receipt_path=owner,require_robot_usd_sha=True,require_owner_provenance=True,require_dual_asset_evidence=True,analytical_usd_path=assets["analytical_usd_path"],analytical_manifest_path=assets["analytical_manifest_path"],analytical_manifest_sha256=assets["analytical_manifest_sha256"])
    need(gate["ready_for_stage2_render"],"previous canonical Stage1 gate")
    return {"source_owner_sha256":owner_sha,"source_worker_spec_sha256":sha(sp),"source_receipt_sha256":sha(rp),"source_plan_npz_sha256":sha(p),"source_cert_npz_sha256":sha(c),"seed":case["seed"],"controls":cert["steps_executed"],"dual_asset_contract_digest":spec["dual_asset_contract_digest"]},spec,assets

def plan_for(args):
    base,spec,assets=source(args.stage1_owner,args.stage1_owner_sha)
    return {**base,"out":str(args.out.resolve()),"schema":"native_live_handover_gui_diagnostic_plan_v1","source_code":{k:sha(ROOT/k) for k in ("scripts/preview_live_handover.py","src/bimanual_so101/sim/live_handover_viewer.py","src/bimanual_so101/data/batched_factory.py","src/bimanual_so101/sim/newton_runtime.py","src/bimanual_so101/sim/gpu_guard.py")},"owner_guard":{"wall_s":300,"cap_vram_mib":24576,"max_idle_vram_mib":args.idle_mib,"min_admission_ram_gib":24,"hard_min_ram_gib":20},"scope":"repeat actual guarded expert, static assets and canonical physical controls; viewer only; not a training dataset"},spec,assets

def cpu_config(spec):
    from isaaclab.app.sim_launcher import validate_launch
    from bimanual_so101.sim.newton_runtime import build_m16_closed_loop_scene_cfg
    cfg=build_m16_closed_loop_scene_cfg(physics_backend="ov_physx",renderer_variant="none",motor_profile_name="ov_physx_fallback",num_envs=1,enable_cameras=False,enable_contacts=True,environment_profile=spec["environment_profile"],robot_usd_path=spec["robot_usd_path"])
    # Exact canonical Stage1 configuration before optional viewer.
    before=cfg.scene.to_dict();physics=cfg.sim.physics.to_dict()
    kwargs={"headless":True,"visualizer":"none","device":"cuda:0","enable_cameras":False}
    LiveHandoverViewer(Path(".")).configure(cfg,kwargs)
    _,kit=validate_launch(cfg,kwargs);view=cfg.sim.visualizer_cfgs[0].backend
    after=cfg.scene.to_dict();key=view.rtx_camera_path.rsplit("/",1)[-1]
    need(not kit and key in after and cfg.sim.physics.to_dict()==physics and all(after[k]==v for k,v in before.items()),"only extra dedicated viewport; exact pre-existing scene/physics config")
    need(not any(hasattr(cfg.scene,c) and getattr(cfg.scene,c) is not None for c in ("overview","left_wrist","right_wrist")),"original policy cameras remain disabled")
    return {"kit_sources":[],"original_scene_fields_unchanged":True,"physics_unchanged":True,"extra_viewport_path":view.rtx_camera_path,"policy_cameras_enabled":False,"physics_hz":60,"control_hz":20,"gpu_touched":False}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--stage1-owner",type=Path,required=True);p.add_argument("--stage1-owner-sha",required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--idle-mib",type=int,choices=(4096,5120),default=4096);p.add_argument("--approval",type=Path);p.add_argument("--approval-sha");p.add_argument("--execute",action="store_true");p.add_argument("--explicit-go",action="store_true");p.add_argument("--_worker",action="store_true",help=argparse.SUPPRESS)
    x=p.parse_args();out=x.out.resolve();plan,spec,assets=plan_for(x)
    if not x.execute:
        need(os.getenv("CUDA_VISIBLE_DEVICES")=="" and not out.exists(),"CPU-only fresh plan")
        print(json.dumps({"plan":plan,"viewport_cpu":cpu_config(spec)},indent=2));return 0
    need(x.explicit_go and x.approval and sha(x.approval)==x.approval_sha and read(x.approval)["plan"]==plan and read(x.approval)["viewport_cpu"]["physics_unchanged"] is True,"exact independently reviewed plan")
    need(os.getenv("CUDA_VISIBLE_DEVICES")=="0" and os.getenv("DISPLAY") and all(os.getenv(k)=="1" for k in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE")),"explicit offline X11 live scope")
    if not x._worker:
        need(not out.exists(),"fresh output")
        from bimanual_so101.sim.gpu_guard import run_owned_gpu_subprocess
        out.mkdir(parents=True);write_new(out/"plan.json",plan)
        guard=run_owned_gpu_subprocess([sys.executable,"-B",str(Path(__file__).resolve()),*sys.argv[1:],"--_worker"],**plan["owner_guard"],require_offline=True,require_idle_release=True,log_path=out/"worker.log",owner_pid_env_key="SO101_LIVE_HANDOVER_OWNER")
        f=out/"worker_receipt.json";r=read(f) if f.is_file() else {}
        ok=guard["status"]=="pass" and guard["exit_code"]==0 and guard["post_idle_verified"] and guard["cleanup_completed"] and guard["pgid_reaped"] and r.get("status")=="PASS_ACTUAL_LIVE_GUI_DIAGNOSTIC"
        if ok:
            ok=sha(out/"moving_window_evidence.json")==r["window_evidence_sha256"] and sha(out/"gui_diagnostic_cert/stage1_cert_receipt.json")==r["native_diagnostic_receipt_sha256"] and all(sha(out/v["path"])==v["frame_sha256"] for v in read(out/"moving_window_evidence.json")["frames"])
        write_new(out/"owner_receipt.json",{"schema":"actual_live_gui_handover_owner_diagnostic_v1","status":"pass" if ok else "HOLD","guard":guard,"worker_sha256":sha(f) if f.is_file() else None,"not_standard_stage2_admission":True})
        return 0 if ok else 4
    from bimanual_so101.core.file_lock import is_file_locked
    from bimanual_so101.core.ownership import check_canonical_owner_pid
    from bimanual_so101.sim.gpu_guard import DEFAULT_GPU_LOCK_PATH
    owner_ok,owner_diag=check_canonical_owner_pid("SO101_LIVE_HANDOVER_OWNER")
    need(owner_ok and (os.name=="nt" or os.getpgrp()==os.getpid()) and read(out/"plan.json")==plan,f"exact owned child: {json.dumps(owner_diag,sort_keys=True)}")
    if not is_file_locked(DEFAULT_GPU_LOCK_PATH):
        raise RuntimeError("Owner lock absent")
    from bimanual_so101.data.batched_factory import run_stage1_batched_certification
    viewer=LiveHandoverViewer(out)
    result=run_stage1_batched_certification(spec["planned_cases"],out/"gui_diagnostic_cert",num_envs=1,environment_profile=spec["environment_profile"],device="cuda:0",max_total_vram_mib=24576,robot_usd_path=spec["robot_usd_path"],dual_asset_contract=assets,quota_tight=True,stop_after_quotas={"cat1_normal":1},source="live_gui_guarded_diagnostic_only",owner_id="live_gui_diagnostic_owner_not_stage2",profile_id=spec["profile_id"],allow_sibling_continue_on_guard_failure=False,live_viewer=viewer)
    evidence=read(out/"moving_window_evidence.json");rows=result["ledger"];ok=False;err=None
    try:
        need(len(rows)==1 and result["accepted_count"]==1 and rows[0]["strict_passed"] and rows[0]["relaxed_passed"] and rows[0]["guard_failure"] is None,"actual GUI native strict task failure")
        crt=result["certified_records"][0];need(crt["seed"]==plan["seed"] and crt["steps_executed"]==plan["controls"] and evidence["control_ticks"]==crt["steps_executed"] and evidence["visual_proof_complete"],"complete actual moving GUI trial")
        with np.load(crt["cert_npz_path"],allow_pickle=False) as z,np.load(spec["planned_cases"][0]["npz_path"],allow_pickle=False) as orig:
            need(np.array_equal(z["requested_actions_12"],orig["joint_targets_12d"]) and np.array_equal(z["applied_targets_12"],z["requested_actions_12"]) and np.array_equal(z["states_36"][:,:12],z["q_20hz"]) and np.array_equal(z["states_36"][:,12:24],z["qd_20hz"]) and np.array_equal(z["states_36"][1:,24:],z["applied_targets_12"][:-1]) and np.array_equal(z["states_36"][0,24:],z["reset_held_target_12"]) and np.array_equal(z["control_tick_ids"],np.arange(plan["controls"])),"actual new causal native tape")
        ok=True
    except Exception as e:err=str(e)
    write_new(out/"worker_receipt.json",{"status":"PASS_ACTUAL_LIVE_GUI_DIAGNOSTIC" if ok else "HOLD","error":err,"native_diagnostic_receipt_sha256":sha(out/"gui_diagnostic_cert/stage1_cert_receipt.json"),"window_evidence_sha256":sha(out/"moving_window_evidence.json"),"not_standard_stage2_admission":True})
    return 0 if ok else 4
if __name__=="__main__":raise SystemExit(main())
