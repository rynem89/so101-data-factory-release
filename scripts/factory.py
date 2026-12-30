#!/usr/bin/env python3
"""Beginner front door for the guarded SO-101 factory. Default: print exact commands, no execution."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys

ROOT=Path(__file__).resolve().parents[1]
TASKS={
 "handover":("cube_handover_v1","Left picks red cube, transfers mid-air to right, right releases into basket, both return home.","Native reference; full guarded factory and policy recipes."),
 "stack":("cooperative_stack_bimanual_v1","Two arms concurrently stage and stack three cubes, then retreat.","Reviewed nominal and corrected randomized N1 sources; source-specific."),
 "sorting":("multicolor_cube_sort_v1","Both arms match colors; Green is transferred via table support before placement.","Two exact R-to-L source routes; not arbitrary color assignments."),
 "cloth":("bimanual_cloth_fold_v1","Both arms manipulate a deformable cloth.","HOLD: live physics and rigid export not qualified."),
 "box":("handled_loaded_box_source_v1","Both arms lift the handled box with 20 loose parts, move it forward to a centered shelf, release and retreat without spilling.","Exact reviewed source-specific initial inspection, guarded N1 headless capture and separate CPU LeRobot conversion; no generic randomization."),
}
CATEGORIES={"normal":"cat1_normal","pickup":"cat2_pickup_corr","handover":"cat3_handover_corr","dual":"cat4_dual_corr"}
MAPPING={"ov_physx":"OVPhysX","ovrtx_pathtraced":"OVRTX real-time path tracing"}
METRICS={"strict1050":"full verified pickup/lift, handover, clean basket placement and both arms home for 3 s within 52.5 s; monitored in-jaw slip >5 mm or >10° fails strict",
 "strict900":"same strict criteria within 45 s",
 "relaxed_rw_retreat":"same full task within 82.5 s; slip recorded rather than automatic failure, clean basket settle and 3 s simultaneously resting cube + both arms home; original hard physical guards remain active",
 "domain":"simulation only, identical native task/metric for reference policy comparisons"}
class Held(ValueError):pass
def need(ok,message):
 if not ok:raise Held(message)
def sha(p):
 with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def path(v):return str(Path(v).expanduser().resolve())
def interpreter(v):
 # Do not resolve symlinks: a native venv executable needs its own adjacent pyvenv.cfg.
 return os.path.abspath(os.path.expanduser(str(v)))
def digest(v):
 need(isinstance(v,str) and len(v)==64 and all(c in "0123456789abcdef" for c in v),"Expected reviewed lowercase SHA-256")
 return v
def require(a,*names):
 for n in names:need(getattr(a,n,None) is not None,f"--{n.replace('_','-')} is required for this route")
def opt(args,key,value):
 if value is not None:args.extend([key,str(value)])
def opts(args,key,values):
 for v in values or []:args.extend([key,str(v)])
def asset_args(a,required=True):
 if not getattr(a,"asset_root",None):
  need(not required,"Supply --asset-root with your licensed canonical local dual USDs; see docs/BUILD_YOUR_OWN.md")
  return []
 require(a,"manifest_sha")
 root=Path(path(a.asset_root));return ["--robot-usd-path",str(root/"source_physx_native_hulls_GEOMETRY_ONLY.usd"),"--analytical-usd-path",str(root/"camera_equipped/robotstudio_camera.usda"),"--analytical-manifest-path",str(root/"camera_equipped/portable_manifest.json"),"--analytical-manifest-sha256",digest(a.manifest_sha)]
def guard_args(a,train=False):
 need(4096<a.vram_cap<=28672 and a.vram_cap>a.idle_cap,"Set a measured VRAM cap <=28672 MiB, above allowed idle reservation")
 need(60<=a.wall<=28800,"Bound the owner wall clock to 60–28800 s")
 return ["--max-total-vram-mib",str(a.vram_cap),"--max-idle-vram-mib",str(a.idle_cap),
         "--min-admission-ram-gib","24","--hard-min-ram-gib","20","--wall-s",str(a.wall),"--lock-timeout-s","0"]
def canonical_settings(a):
 need(a.physics=="ov_physx" and a.motor=="ov_physx_fallback","Other solver/motor profiles are unqualified")
 need(1<=a.cert_envs<=16 and 1<=a.render_envs<=16 and 1<=a.workers<=12,"Start N1; bounded wrapper supports 1–16 worlds and 1–12 planners")
 if a.execute:
  need(a.resolution=="480x480" and not a.camera_pose and a.overview_preset is None,"Noncanonical camera/resolution is CPU-preview only; separately qualify first")
def common_factory(a):
 canonical_settings(a)
 v=["--task",TASKS[a.task][0],"--environment-profile","m16_hybrid_legacy_overhead_v1","--arm-layout","tabletop_parallel_v1","--home-pose","folded_home_v1","--renderer-variant","ovrtx_pathtraced","--resolution",a.resolution,"--num-cert-envs",str(a.cert_envs),"--num-render-envs",str(a.render_envs),"--cpu-workers",str(a.workers),"--out-dir",path(a.out),*guard_args(a)]
 opt(v,"--overview-camera-preset",a.overview_preset);opts(v,"--custom-camera-pose",a.camera_pose)
 v+=asset_args(a,a.execute)
 return v
def command(a,script,args):
 return [interpreter(a.python),"-B",str(ROOT/"scripts"/script),*map(str,args)]
def plan(a,scope,check,live=None,gpu=True,outputs=()):
 note=TASKS.get(getattr(a,"task",None))
 blocker=None
 if live and gpu and a.op in ("expert","generate","export","evaluate") and not getattr(a,"asset_root",None) and not (a.task=="box" and getattr(a,"robot_asset_root",None)) and not (a.op=="expert" and (a.gui or a.mode=="gui")):
  live=None;blocker="Supply licensed --asset-root and reviewed --manifest-sha to enable the native owner command."
 return {"scope":scope,"execute_blocker":blocker,"task":note[0] if note else None,"task_description":note[1] if note else None,
         "qualification":note[2] if note else None,"check":command(a,*check) if check else None,
         "execute":command(a,*live) if live else None,"execute_gpu":gpu,"outputs":list(outputs),"metrics":METRICS if a.op=="evaluate" else None}
def reviewed_rigid_preview(a):
 # Native preview owns full bundle verification; read its literal exact allowlist
 # without importing or executing simulator modules. Absent capability means HOLD.
 native=(ROOT/"scripts/preview_native_scene.py").read_text()
 tree=ast.parse(native);decl=next((n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="REVIEWED_RIGID_PREVIEW" for t in n.targets)),None)
 need(decl is not None,"Task-specific native static viewer is not installed; use --mode info or recorded")
 reviewed=ast.literal_eval(decl.value);need(TASKS[a.task][0] in reviewed,"Task-specific native static viewer is not qualified")
 seed,pin=reviewed[TASKS[a.task][0]]
 need(not a.show_storage,"Exact rigid task has no inactive storage pad")
 if a.source_run:
  need(a.plan_bundle is None and a.bundle_sha is None,"Choose --source-run or exact --plan-bundle/--bundle-sha")
  r,o,_,run_digest=source_receipt(a);receipt=json.loads(r.read_text());owner=json.loads(o.read_text());prov=receipt["provenance"]
  w=Path(path(a.source_run))/"stage1_worker_spec.json"
  need(w.is_file() and sha(w)==owner['artifacts'].get('stage1_worker_spec_sha256'),"Missing or invalid source worker spec")
  spec=json.loads(w.read_text())
  need(prov.get('source')==spec.get('source')=='plan_bundle_bridge' and prov.get('plan_bundle_manifest_sha256')==spec.get('plan_bundle_manifest_sha256')==pin and spec.get('run_request_digest')==run_digest and spec.get('task_id')==TASKS[a.task][0] and prov['job_spec']['seeds']==[seed] and spec['job_spec']['seeds']==[seed],"Source owner/bundle/seed is not the exact reviewed singleton")
  a.plan_bundle=Path(spec['plan_bundle_dir']);a.bundle_sha=pin
 require(a,'plan_bundle','bundle_sha')
 need(a.seed in (None,seed) and digest(a.bundle_sha)==pin,"Exact reviewed seed and bundle digest required")
 a.seed=seed
 bundle=Path(path(a.plan_bundle));m=bundle/'plan_job_manifest.json'
 # The native bundle verifier will independently verify every referenced file.
 need(bundle.is_dir() and m.is_file(),"Exact source bundle or manifest has moved or is missing")
 doc=json.loads(m.read_text());body={k:v for k,v in doc.items() if k!="bundle_manifest_sha256"}
 canonical=json.dumps(body,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False)
 need(doc.get("bundle_manifest_sha256")==pin==hashlib.sha256(canonical.encode("utf-8")).hexdigest(),"Bundle canonical manifest no longer matches the exact reviewed digest")
 return ["--plan-bundle-dir",str(bundle),"--expected-bundle-manifest-sha256",pin]
def box_source_args(a):
 require(a,"box_source","robot_asset_root","out")
 need(not getattr(a,"asset_root",None) and not getattr(a,"manifest_sha",None),"Box uses its dedicated task-local robot asset root, not the canonical handover assets")
 source=Path(path(a.box_source));robot=Path(path(a.robot_asset_root))
 need((source/"manifest.json").is_file() and robot.is_dir(),"Supply the exact externally prepared box bundle and licensed robot asset directory")
 return ["--source",str(source),"--robot-asset-root",str(robot)]
def box_live(a,script,check,live,outputs,scope):
 if not a.code_sha:
  q=plan(a,scope,(script,check),None,True,outputs);q["execute_blocker"]="Run --check to obtain the actual code_sha256 from the native preflight, then supply --code-sha; no launch until verified.";return q
 return plan(a,scope,(script,check),(script,[*live,"--code-sha",digest(a.code_sha),"--execute","--explicit-go"]),True,outputs)
def make_box_view(a):
 need(a.seed is None and not a.source_run and not a.plan_bundle and not a.bundle_sha,"Box uses the fixed verified centered-forward source, not a seed or rigid bundle")
 need(not a.show_controls and not a.show_storage,"Box native inspector is clean and does not show inactive storage")
 need(5<=a.display_seconds<=120 and a.display_seconds+30<=a.wall<=300,"Bound native box preview")
 need("--vram-cap" not in getattr(a,"_provided_options",set()) or a.vram_cap==24576,"Box inspector has its own fixed native 24576MiB cap; do not substitute another cap")
 v=[*box_source_args(a),"--view",a.view,"--display-seconds",str(a.display_seconds),"--wall-s",str(a.wall),"--max-idle-vram-mib",str(a.idle_cap)]
 return box_live(a,"preview_handled_box_source.py",v,[*v,"--out",path(a.out)],[path(a.out),path(a.out/"overview.ppm"),path(a.out/"left_wrist.ppm"),path(a.out/"right_wrist.ppm")],"Source-specific static native box and all20 loose parts: actual three cameras, no physics steps or expert actions. Native owner fixed cap24576MiB.")
def make_box_expert(a):
 need(a.op=="expert" and a.mode=="headless" and not a.gui,"Exact box expert supports headless capture only; no bulk generation or moving GUI")
 need(a.seed==985100 and a.category=="normal" and a.count==10 and a.workspace=="coverage_20mm_15deg" and not a.source_parquet and not a.render and not a.stage1_only and not a.plan_bundle and not a.bundle_sha and not a.source_run and not a.stage1_owner and not a.stage1_owner_sha and not a.approval and not a.approval_sha and not a.correction_source and not a.correction_sha and not a.capture_correction_source and not a.relay_reference,"Box is exact source-specific capture, not ScheduleGen seeds/categories, generic Stage1 or correction")
 need(a.cert_envs==a.render_envs==a.workers==1 and a.resolution=="480x480" and not a.camera_pose and a.overview_preset is None,"Exact box source owns N1 three-camera480 settings")
 need(not ({"--wall","--vram-cap","--idle-cap","--seed","--count","--workspace","--category"}&getattr(a,"_provided_options",set())),"Box expert native owner uses fixed source and 600s/24576MiB/5120 idle; omit generic seed/resource switches")
 v=box_source_args(a)
 return box_live(a,"run_handled_box_source.py",[*v,"--preflight"],[*v,"--out",path(a.out)],[path(a.out),str(Path(path(a.out)).with_suffix(".owner.json")),path(a.out/"overview.mp4"),path(a.out/"left_wrist.mp4"),path(a.out/"right_wrist.mp4")],"Guarded source-specific N1 actual physics and three-camera causal capture; no generic Stage1 or automatic export. Native owner fixed 600s/24576MiB/5120 idle, then CPU export separately.")
def make_box_export(a):
 require(a,"source_run","owner_sha","out")
 need(not a.dataset and not a.proof and not a.proof_sha and not a.causal12 and not a.asset_root and not a.manifest_sha,"Box source conversion uses the exact native capture and externally recorded owner SHA, without rerender")
 capture=Path(path(a.source_run));owner=capture.with_suffix(".owner.json")
 need(capture.is_dir() and owner.is_file() and sha(owner)==digest(a.owner_sha),"Actual capture owner missing or digest mismatch")
 o=json.loads(owner.read_text());need(o.get("status")=="pass" and o.get("code_sha256") and o.get("capture_path")==str(capture),"Capture lacks current portable native owner code/path proof; an older successful recording can be verified as an existing dataset, not re-admitted here")
 v=["--capture",str(capture),"--owner",str(owner),"--owner-sha",a.owner_sha]
 return plan(a,"CPU-only original native capture admission, then standard LeRobot v3 action/state/three-camera conversion. No physics replay or training.",("check_handled_box_capture.py",v),("export_handled_box_source.py",[*v,"--out",path(a.out),"--explicit-go"]),False,[path(a.out/"dataset"),path(a.out/"source_export_receipt.json")])
def make_view(a):
 if a.mode=="recorded":
  need(not a.source_run and not a.plan_bundle and not a.bundle_sha,"Recorded playback takes --dataset or --video-dir, not a static source bundle")
  need(bool(a.dataset)!=bool(a.video_dir),"Choose exactly one --dataset or --video-dir")
  v=["--dataset-dir",path(a.dataset)] if a.dataset else ["--video-dir",path(a.video_dir)]
  v+=["--clip",str(a.clip)]
  require(a,"out")
  return plan(a,"Read-only recorded three-camera display; not live physics",("preview_demo.py",v+["--check"]),("preview_demo.py",v+["--out",path(a.out)]),False,[path(a.out)])
 if a.task=="box":
  need(a.mode=="static","Use --task box static with the exact source bundle, or recorded playback")
  return make_box_view(a)
 if a.mode=="info":
  need(not a.source_run and not a.plan_bundle and not a.bundle_sha,"Use static mode to inspect an exact native source bundle")
  need(a.task in ("handover","stack","sorting"),TASKS[a.task][2])
  return plan(a,"CPU task/scene/camera contract inspection",("so101_factory.py",["inspect","--task",TASKS[a.task][0],"--profile","canonical_n1","--allow-unqualified","--json"]),None,False)
 need(a.task in ("handover","stack","sorting"),"This task needs a source-specific native viewer. Use --mode recorded for actual clips; see task guide.")
 need(60<=a.wall<=300 and 5<=a.display_seconds<=120 and a.wall>=a.display_seconds+30 and a.idle_cap<a.vram_cap<=28672,"Bound native viewer display and memory")
 if a.task=="handover":
  need(not a.source_run and not a.plan_bundle and not a.bundle_sha,"Handover uses its configured seed, not a rigid source bundle")
  source=[]
 else:source=reviewed_rigid_preview(a)
 require(a,"out");v=["--task",TASKS[a.task][0],*asset_args(a),*source, "--out",path(a.out),"--wall-s",str(a.wall),"--display-seconds",str(a.display_seconds),"--max-total-vram-mib",str(a.vram_cap),"--max-idle-vram-mib",str(a.idle_cap)]
 if a.seed is not None:v+=["--seed",str(a.seed)]
 if a.show_controls:v+=["--show-controls"]
 if a.show_storage:v+=["--show-storage"]
 if a.capture_sensors or a.view!="perspective":
  # Feature remains unavailable until the independently qualified native sensor-view source is installed.
  native=(ROOT/"scripts/preview_native_scene.py").read_text()
  need("--capture-sensors" in native and '"--view"' in native,"Native sensor-view extension not installed/qualified for this task")
  v+=["--capture-sensors","--view",a.view]
 return plan(a,"Actual static native initial configured reset (no physical control); native 480 cameras and fixed solver; inspector not a demo",("preview_native_scene.py",v),("preview_native_scene.py",v+["--execute","--explicit-go"]),True,[path(a.out)])
def pinned_bundle(a):
 require(a,"plan_bundle","bundle_sha")
 need(a.cert_envs==a.render_envs==1 and a.workers==1,"Reviewed other-task N1 bundle requires 1 cert/1 render/1 worker")
 v=["--plan-bundle-dir",path(a.plan_bundle),"--expected-bundle-manifest-sha256",digest(a.bundle_sha)]
 if a.task=="sorting":
  require(a,"relay_reference")
  need(a.correction_source is None and a.correction_sha is None and not a.capture_correction_source,"Stack measured-grasp switches do not apply to sorting")
  v+=["--supported-sort-relay-reference-cert",path(a.relay_reference)]
 elif a.task=="stack":
  need(a.relay_reference is None,"Sorting retention certificate is not a stack reference")
  if a.capture_correction_source:v+=["--capture-simscale-source-boundary"]
  if a.correction_source or a.correction_sha:
   require(a,"correction_source","correction_sha")
   need(not a.capture_correction_source,"Source capture and measured correction are mutually exclusive")
   v+=["--enable-simscale-grasp-correction","--simscale-source-cert-npz",path(a.correction_source),"--simscale-source-cert-sha256",digest(a.correction_sha)]
 return v
def make_generation(a):
 if a.task=="box":return make_box_expert(a)
 need(not (a.render and a.stage1_only),"Choose render or stage1-only, not both")
 need(a.op=="expert" or not (a.gui or a.mode=="gui"),"Bulk generation is headless; use expert --mode gui")
 if a.op=="expert" and (a.gui or a.mode=="gui"):
  need(a.task=="handover","Only previously accepted native handover source is supported for moving GUI")
  require(a,"out")
  if a.source_run:
   need(not a.stage1_owner and not a.stage1_owner_sha,"Use --source-run OR explicit owner and SHA")
   r,o,_,_=source_receipt(a)
   d=json.loads(r.read_text());need(d['attempted_count']==d['accepted_count']==1 and d['num_envs']==1,"GUI expects exactly one accepted native episode")
   a.stage1_owner=o;a.stage1_owner_sha=sha(o)
  require(a,"stage1_owner","stage1_owner_sha")
  v=["--stage1-owner",path(a.stage1_owner),"--stage1-owner-sha",digest(a.stage1_owner_sha),"--out",path(a.out),"--idle-mib",str(a.idle_cap)]
  live=None
  if a.approval or a.approval_sha:
   require(a,"approval","approval_sha");live=("preview_live_handover.py",v+["--approval",path(a.approval),"--approval-sha",digest(a.approval_sha),"--execute","--explicit-go"])
  return plan(a,"Moving GUI is separate source-bound diagnostic; first obtain accepted headless expert owner and independently review native plan",("preview_live_handover.py",v),live,True,[path(a.out)])
 need(a.task in ("handover","stack","sorting"),TASKS[a.task][2])
 require(a,"out")
 v=common_factory(a)
 if a.task!="handover":
  need(a.op=="expert","Only handover supports bulk generation here; other tasks require exact reviewed N1 source")
  need(a.category=="normal" and not a.source_parquet,"Reviewed source bundle defines its own category/seed/trajectory; do not supply custom ScheduleGen inputs")
  need(not a.render,"Other tasks must certify then export separately; no implicit Stage2 admission")
  v+=pinned_bundle(a)
  return plan(a,"Reviewed-source N1 physical qualification only; acceptance not promised. Export separately.",("run_two_stage_factory.py",["--mode","plan_only",*v]),("run_two_stage_factory.py",["--mode","stage1_only",*v,"--allow-unqualified-task","--execute","--explicit-go"]),True,[path(a.out/"stage1_cert"),path(a.out/"owner_receipt.json")])
 need(not a.plan_bundle and not a.correction_source and not a.correction_sha and not a.capture_correction_source and not a.relay_reference,"Non-handover reviewed source switches do not apply to ScheduleGen")
 count=1 if a.op=="expert" else a.count
 need(1<=count<=1000,"Use 1–1000 candidate attempts; no guarantee of accepted count")
 if a.op=="expert":need(a.cert_envs==a.render_envs==1,"Expert defaults to one world")
 v+=["--categories",CATEGORIES[a.category],"--count-per-category",str(count),"--seed-base",str(a.seed),"--workspace-mode",a.workspace]
 if a.source_parquet:v+=["--source-parquet",path(a.source_parquet)]
 # Stage1-only for bulk unless explicitly rendering. Expert runs both by default unless --stage1-only.
 mode="full" if ((a.op=="expert" and not a.stage1_only) or (a.op=="generate" and a.render)) else "stage1_only"
 outputs=[path(a.out/"stage1_cert"),path(a.out/"owner_receipt.json")]
 if mode=="full":outputs+=[path(a.out/"dataset/lerobot_v3_dataset"),path(a.out/"dataset/sha256_manifest.json")]
 return plan(a,"ScheduleGen plans/schedules scripted expert motion; native Stage1 rejects failures before optional accepted-only Stage2. Not policy training. Category "+a.category,("run_two_stage_factory.py",["--mode","plan_only",*v]),("run_two_stage_factory.py",["--mode",mode,*v,"--execute","--explicit-go"]),True,outputs)
def source_receipt(a):
 require(a,"source_run")
 base=Path(path(a.source_run));r=base/"stage1_cert/stage1_cert_receipt.json";o=base/"owner_receipt.json"
 need(r.is_file() and o.is_file(),"Expected source-run/stage1_cert/stage1_cert_receipt.json and owner_receipt.json")
 d=json.loads(r.read_text());owner=json.loads(o.read_text());rh=sha(r);prov=d["provenance"];st=owner["stages"]["stage1"]
 need(prov["task_id"]==TASKS[a.task][0] and prov["run_request_digest"]==owner["run_request_digest"] and owner["artifacts"]["stage1_receipt_sha256"]==rh,"Task/source/owner lineage mismatch")
 need(owner["status"]=="pass" and st["exit_code"]==0 and st["cleanup_completed"] and st["pgid_reaped"] and st["post_idle_verified"] and d["accepted_count"]>0,"Stage1 source not accepted/released")
 return r,o,rh,prov["run_request_digest"]
def existing_dataset(a):
 need(bool(a.dataset)!=bool(a.source_run),"Choose --dataset or --source-run completed Stage2 directory")
 if a.dataset:return Path(path(a.dataset))
 root=Path(path(a.source_run));ds=root/"dataset/lerobot_v3_dataset";meta=root/"dataset";ownerp=root/"owner_receipt.json"
 need(ownerp.is_file() and (meta/"dataset_manifest.json").is_file(),"Expect completed native Stage2 owner and dataset manifest")
 o=json.loads(ownerp.read_text());m=json.loads((meta/"dataset_manifest.json").read_text());st=o["stages"]["stage2"]
 need(o["status"]=="pass" and st["exit_code"]==0 and st["cleanup_completed"] and st["pgid_reaped"] and st["post_idle_verified"],"Stage2 owner not released/pass")
 need((m.get("task_id")==TASKS[a.task][0] or (m.get("task_id") is None and a.task=="handover" and "job_spec" not in m)) and m["total_episodes"]>0 and m["total_frames"]>0 and m["stage2_run_request_digest"]==o["run_request_digest"],"Existing dataset task/owner mismatch")
 art=o.get("artifacts",{})
 if art.get("dataset_manifest_sha256"):need(sha(meta/"dataset_manifest.json")==art["dataset_manifest_sha256"],"Dataset manifest owner digest mismatch")
 ca=meta/"stage2_causal_36d_receipt.json";need(ca.is_file() and sha(ca)==m["quality_checks"]["stage2_causal_36d_receipt_sha256"] and json.loads(ca.read_text())["ok"],"Missing or invalid causal export evidence")
 h=json.loads((meta/"sha256_manifest.json").read_text());need(isinstance(h,dict) and len(h)==m["quality_checks"]["sha256_count"],"Missing/inconsistent payload manifest")
 for k,v in h.items():
  p=Path(k);need(not p.is_absolute() and ".." not in p.parts and (ds/p).is_file() and not (ds/p).is_symlink() and (ds/p).resolve().is_relative_to(ds),"Invalid existing payload path")
  need(sha(ds/p)==digest(v),"Existing accepted dataset payload mismatch")
 return ds

def make_export(a):
 if a.format!="verify":
  need(not a.manifest,"Dataset --manifest belongs to dataset verification; native export uses its own source proof")
  need(not a.manifest_sha or (a.format=="lerobot" and a.task!="box" and a.asset_root),"Native --manifest-sha is the licensed analytical asset digest and requires --asset-root; dataset verification also requires --manifest")
 if a.task=="box" and a.format=="lerobot":return make_box_export(a)
 if a.format=="cosmos":
  require(a,"out")
  need(a.task=="handover","Cosmos recipe currently exact handover Clean100 only")
  require(a,"dataset")
  v=["--dataset",path(a.dataset),"--out",path(a.out),"--data-profile",a.data_profile]
  return plan(a,"CPU native Cosmos exact Clean100 training contract; not a new arbitrary-data adapter",None,("export_cosmos_training_contract.py",v),False,[path(a.out)])
 if a.format=="verify":
  ds=existing_dataset(a)
  v=["--dataset-dir",str(ds)]
  if a.causal12:v+=["--require-causal12-only"]
  else:v+=["--require-causal-36d"]
  if a.manifest or a.manifest_sha:
   require(a,"manifest","manifest_sha")
   need(not a.source_run,"Choose explicit dataset/manifest or accepted source-run lookup")
   v+=["--sha256-manifest" if a.causal12 else "--factory-manifest",path(a.manifest),"--expected-manifest-sha256",digest(a.manifest_sha)]
  elif a.source_run and not a.causal12:
   mf=Path(path(a.source_run))/"dataset/sha256_manifest.json";v+=["--factory-manifest",str(mf),"--expected-manifest-sha256",sha(mf)]
  return plan(a,"CPU LeRobot causal schema verification; completed source-run also verifies owner and every payload SHA without rerender",("verify_dataset.py",v),None,False,[str(ds)])
 require(a,"out")
 need(a.task in ("handover","stack","sorting"),TASKS[a.task][2])
 r,o,rh,run=source_receipt(a)
 src=json.loads(r.read_text());job=src["provenance"].get("job_spec") or {}
 if a.cert_envs is None:a.cert_envs=int(job.get("num_cert_envs",src["num_envs"]))
 if a.render_envs is None:a.render_envs=int(job.get("num_render_envs",a.cert_envs))
 if a.workers is None:a.workers=int(job.get("cpu_workers",1))
 v=common_factory(a)+["--stage1-receipt",str(r),"--stage1-owner-receipt",str(o),"--expected-stage1-receipt-sha256",rh,"--expected-stage1-run-request-digest",run]
 if a.task=="sorting":
  require(a,"proof","proof_sha");need(a.cert_envs==a.render_envs==1,"Reviewed sorting source is N1")
  v+=["--supported-source-proof",path(a.proof),"--expected-supported-source-proof-sha256",digest(a.proof_sha)]
 elif a.proof or a.proof_sha:raise Held("This source-specific proof option is for exact same-color sorting only")
 live=v+(["--allow-unqualified-task"] if a.task!="handover" else [])
 return plan(a,"Stage2 replays accepted measured source states only; renders actual synchronized RGB and causal standard LeRobot v3 used by ACT/Diffusion",("run_two_stage_factory.py",["--mode","stage2_only",*v]),("run_two_stage_factory.py",["--mode","stage2_only",*live,"--execute","--explicit-go"]),True,[path(a.out/"dataset/lerobot_v3_dataset"),path(a.out/"dataset/sha256_manifest.json"),path(a.out/"owner_receipt.json")])
def verified_manifest(a):
 require(a,"dataset","manifest","manifest_sha")
 root=Path(path(a.dataset));m=Path(path(a.manifest));expected=digest(a.manifest_sha)
 need(m.is_file() and sha(m)==expected,"Manifest file does not match reviewed SHA")
 # Complete relative byte manifest only; no traversal or missing media. Native worker re-verifies bytes.
 d=json.loads(m.read_text())
 need(isinstance(d,dict) and d,"Nonempty relative payload manifest required")
 for k,v in d.items():
  p=Path(k);need(not p.is_absolute() and ".." not in p.parts and str(p)==k and isinstance(v,str),"Only safe relative payload entries are supported")
  digest(v)
  q=root/p;need(q.is_file() and not q.is_symlink() and q.resolve().is_relative_to(root),"Missing or escaped dataset payload: "+k)
  if a.check or a.execute:need(sha(q)==v,"Dataset payload SHA mismatch: "+k)
 needed={"meta/info.json","meta/stats.json","meta/tasks.parquet","meta/episodes/chunk-000/file-000.parquet","data/chunk-000/file-000.parquet"}
 need(needed<=set(d),"Manifest does not cover all native metadata/data")
 # Every actual MP4/data/meta payload must be included. Additional summary files are allowed.
 actual={p.relative_to(root).as_posix() for top in ("videos","data","meta") for p in (root/top).rglob("*") if p.is_file()}
 need(actual<=set(d),"Manifest omits dataset payload files")
 return str(root),str(m)
def make_custom_cosmos(a):
 need(a.task in ("handover","stack","sorting"),"Fresh Cosmos recipe requires generic native Stage2 sidecars; one source-specific box conversion and cloth are not admitted")
 require(a,"dataset","manifest","manifest_sha","hub_cache","out","updates","save_every_applied")
 need(not a.resume and not a.resume_config and not a.start_draws and a.start_step is None,"Fresh custom Cosmos wrapper does not offer resume")
 need(500<a.updates<=32000 and 1<=a.save_every_applied<=a.updates and a.updates%a.save_every_applied==0,"Custom Cosmos applied updates >500 and checkpoint interval evenly divides budget")
 need(60<=a.wall<=43200,"Bound native custom owner wall")
 need(not ({"--vram-cap","--idle-cap","--seed","--workers","--phys-batch","--eff-batch","--batch-size","--target-draws","--stage","--gate-stop","--milestone-draws","--backbone"}&getattr(a,"_provided_options",set())),"Custom Cosmos uses exact native recipe settings, fixed owner VRAM and seed; use updates/save interval/wall only")
 ds=Path(path(a.dataset));mf=Path(path(a.manifest))
 need(mf.is_file() and sha(mf)==digest(a.manifest_sha),"Factory payload manifest digest mismatch")
 side=mf.parent/"dataset_manifest.json";causal=mf.parent/"stage2_causal_36d_receipt.json"
 need(side.is_file() and causal.is_file(),"Fresh Cosmos requires native Stage2 dataset manifest + causal receipt")
 table=json.loads(side.read_text());task_id=table.get("task_id")
 need(task_id==TASKS[a.task][0] or (task_id is None and a.task=="handover" and "job_spec" not in table),"Requested task does not match native Stage2 manifest; the older handover manifest lacks task_id and native row prompts remain authoritative")
 v=["--dataset",str(ds),"--manifest",str(mf),"--manifest-sha",a.manifest_sha,"--hub-cache",path(a.hub_cache),"--out",path(a.out),"--updates",str(a.updates),"--save-every-applied",str(a.save_every_applied),"--wall-s",str(a.wall)]
 check=v+["--mode","plan"]
 if a.cpu_receipt and not a.cpu_receipt_sha:check=v+["--mode","cpu-preflight","--cpu-receipt",path(a.cpu_receipt)]
 live=None
 if a.cpu_receipt_sha:
  require(a,"cpu_receipt");need(Path(path(a.cpu_receipt)).is_file() and sha(a.cpu_receipt)==digest(a.cpu_receipt_sha),"Actual reviewed CPU proof digest mismatch")
  live=("train_cosmos_custom.py",[*v,"--mode","execute","--cpu-receipt",path(a.cpu_receipt),"--cpu-receipt-sha",a.cpu_receipt_sha,"--explicit-go"])
 q=plan(a,"Fresh native Stage2 custom Cosmos: exact dataset integrity, actual per-row task prompts and sample order; CPU qualified, distinct from reference benchmark, no GPU learning claim",("train_cosmos_custom.py",check),live,True,[path(a.out)])
 if live is None:q["execute_blocker"]="Run --check with --cpu-receipt on a fresh receipt path, review CPU proof and supply --cpu-receipt-sha before execution."
 return q
def make_train(a):
 if a.model=="cosmos" and a.data_profile=="fresh":return make_custom_cosmos(a)
 need(a.task=="handover","Only handover reference training recipes are qualified; use fresh custom Cosmos for eligible native Stage2 data")
 need(a.updates is None and a.save_every_applied is None,"Applied-update budget options belong to fresh custom Cosmos only")
 require(a,"dataset","out")
 if a.model=="cosmos":
  require(a,"hub_cache")
  need(a.data_profile in ("historical","causal12"),"Cosmos accepts only --data-profile causal12 or historical exact Clean100; fresh arbitrary export HOLD")
  need(not a.resume and not a.resume_config and not a.start_draws and a.start_step is None,"Portable Cosmos training wrapper is fresh only; full-state resume is not offered")
  v=["--dataset",path(a.dataset),"--hub-cache",path(a.hub_cache),"--out",path(a.out),"--data-profile",a.data_profile,"--wall-s",str(a.wall)]
  check=v+["--mode","plan"]
  if a.cpu_receipt:check=v+["--mode","cpu-preflight","--cpu-receipt",path(a.cpu_receipt)]
  live=None
  if a.cpu_receipt and a.cpu_receipt_sha:live=("train_cosmos.py",v+["--mode","execute","--cpu-receipt",path(a.cpu_receipt),"--cpu-receipt-sha",digest(a.cpu_receipt_sha),"--explicit-go"])
  return plan(a,"Exact native Cosmos Clean100 fresh candidate; CPU receipt required, new GPU training not established",("train_cosmos.py",check),live,True,[path(a.out)])
 require(a,"backbone")
 ds,m=verified_manifest(a)
 v=["--dataset-dir",ds,"--sha256-manifest",m,"--backbone-path",path(a.backbone),"--output-dir",path(a.out),"--seed",str(a.seed),*guard_args(a,train=True)]
 if a.data_profile!="historical":v+=["--custom-ablation"]
 if a.model=="act":
  need(not a.resume_config and a.start_step is None,"ACT adaptive resume uses --resume and --start-draws, not Diffusion step/config")
  need((a.start_draws>0)==bool(a.resume),"ACT --resume requires positive --start-draws")
  v+=["--recipe","adaptive_1792k","--phys-batch",str(a.phys_batch),"--eff-batch",str(a.eff_batch),"--start-draws",str(a.start_draws),"--target-draws",str(a.target_draws),"--precision","bf16_fp32loss","--kernel-mode","fast_equiv","--video-backend","torchcodec","--lr-scale-mode","sqrt","--workers",str(a.workers),"--prefetch","2"]
  opt(v,"--resume",path(a.resume) if a.resume else None)
  opt(v,"--milestone-draws",a.milestone_draws)
  script="train_act.py"
 else:
  need(not a.start_draws,"Diffusion resume uses --start-step, not ACT draws")
  if a.stage=="initial_12p5k":need(not a.resume and not a.resume_config and a.start_step is None,"Fresh Diffusion forbids resume parameters")
  else:require(a,"resume","resume_config")
  v+=["--stage",a.stage,"--batch-size",str(a.batch_size),"--num-workers",str(a.workers)]
  opt(v,"--source-checkpoint",path(a.resume) if a.resume else None);opt(v,"--resume-config",path(a.resume_config) if a.resume_config else None);opt(v,"--start-step",a.start_step);opt(v,"--gate-stop",a.gate_stop)
  script="train_diffusion.py"
 return plan(a,"Native "+a.model+" training; nonhistorical data explicitly marked custom ablation, never matched reference score", (script,v+["--dry-run"]),(script,v+["--execute","--explicit-go"]),True,[path(a.out)])
def make_evaluate(a):
 need(a.task=="handover","Current policy evaluator is handover only; do not apply its scores to other tasks")
 require(a,"checkpoint","out","lerobot_python")
 assets=asset_args(a,a.execute)
 if a.model=="cosmos":
  need(a.split=="dev4","Portable Cosmos route supports exact predeclared dev4 only")
  require(a,"dataset","hub_cache")
  v=["--bundle",path(a.checkpoint),"--dataset",path(a.dataset),"--hub-cache",path(a.hub_cache),"--lerobot-python",interpreter(a.lerobot_python),"--out",path(a.out),*assets]
  live=None
  if a.qualification or a.qualification_sha or a.approval or a.approval_sha:
   require(a,"qualification","qualification_sha");v+=["--qualification",path(a.qualification),"--qualification-sha",digest(a.qualification_sha)]
   if a.approval or a.approval_sha:require(a,"approval","approval_sha");live=("eval_cosmos_portable.py",v+["--approval",path(a.approval),"--approval-sha",digest(a.approval_sha),"--execute","--explicit-go"])
  return plan(a,"Portable guarded Cosmos dev4 (qualify native no-motion, then independent exact plan approval); not historical locked40",("eval_cosmos_portable.py",v),live,True,[path(a.out)])
 v=["--policy-type",a.model,"--checkpoint-dir",path(a.checkpoint),"--split",a.split,"--execution-horizon","8","--flow-seed","0","--num-envs","16","--render-mode","factory_exact","--dtype","float32" if a.model=="act" else "bfloat16","--lerobot-python",interpreter(a.lerobot_python),"--output-dir",path(a.out),"--max-total-vram-mib",str(a.vram_cap),"--max-wall-s",str(a.wall),*assets]
 if a.model=="act" and a.split=="locked40":
  if a.diagnostic:v+=["--unselected-diagnostic"]
  else:require(a,"selection","evidence_root","selection_sha");v+=["--act-selection",path(a.selection),"--act-evidence-root",path(a.evidence_root),"--act-selection-sha256",digest(a.selection_sha)]
 return plan(a,"Native guarded handover comparison. Locked40 is reused reference cohort, not untouched holdout",("eval_closed_loop.py",v+["--plan-only"]),("eval_closed_loop.py",v+["--execute","--explicit-go"]),True,[path(a.out)])
def global_opts(p,task=True,resources=False,assets=False):
 if task:p.add_argument("--task",choices=TASKS,default="handover")
 p.add_argument("--python",type=Path,default=Path(sys.executable),help="Correct native simulator or LeRobot Python for delegated command")
 g=p.add_mutually_exclusive_group();g.add_argument("--dry-run",action="store_true",help="Default: print exact commands without executing");g.add_argument("--check",action="store_true",help="Run underlying CPU preflight");g.add_argument("--execute",action="store_true",help="Execute native command through its own owner")
 p.add_argument("--explicit-go",action="store_true");p.add_argument("--out",type=Path)
 if assets:p.add_argument("--asset-root",type=Path);p.add_argument("--manifest-sha")
 if p.prog.split()[-1] in ("view","expert","generate"):
  p.add_argument("--box-source",type=Path);p.add_argument("--robot-asset-root",type=Path);p.add_argument("--code-sha")
 if resources:p.add_argument("--vram-cap",type=int,default=16384);p.add_argument("--idle-cap",type=int,choices=(4096,5120),default=4096);p.add_argument("--wall",type=int,default=900)
def scene_opts(p):
 p.add_argument("--physics",choices=("ov_physx",),default="ov_physx");p.add_argument("--motor",choices=("ov_physx_fallback",),default="ov_physx_fallback")
 p.add_argument("--resolution",default="480x480");p.add_argument("--overview-preset");p.add_argument("--camera-pose",action="append",default=[])
 p.add_argument("--cert-envs",type=int,default=1);p.add_argument("--render-envs",type=int,default=1);p.add_argument("--workers",type=int,default=1)
def build_parser():
 p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="op",required=True)
 s.add_parser("list",help="Five approved families and readiness")
 q=s.add_parser("describe",help="Task roles, geometry/observation settings and route limits");q.add_argument("--task",choices=TASKS,default="handover")
 q=s.add_parser("view",help="Task info, static initial GUI or recorded camera playback");global_opts(q,resources=True,assets=True)
 q.add_argument("--source-run",type=Path);q.add_argument("--plan-bundle",type=Path);q.add_argument("--bundle-sha");q.add_argument("--mode",choices=("static","info","recorded"),default="static");q.add_argument("--seed",type=int);q.add_argument("--display-seconds",type=int,default=15);q.add_argument("--show-controls",action="store_true");q.add_argument("--show-storage",action="store_true");q.add_argument("--capture-sensors",action="store_true");q.add_argument("--view",choices=("perspective","overview","left_wrist","right_wrist"),default="perspective");q.add_argument("--dataset",type=Path);q.add_argument("--video-dir",type=Path);q.add_argument("--clip",type=int,default=0);q.set_defaults(wall=120)
 for op in ("expert","generate"):
  q=s.add_parser(op,help="One expert demonstration" if op=="expert" else "Separate ScheduleGen clean/corrected cohort");global_opts(q,resources=True,assets=True);scene_opts(q)
  q.add_argument("--seed",type=int,default=985100);q.add_argument("--count",type=int,default=10);q.add_argument("--category",choices=CATEGORIES,default="normal");q.add_argument("--workspace",choices=("parity_15mm_10deg","coverage_20mm_15deg"),default="coverage_20mm_15deg");q.add_argument("--source-parquet",type=Path)
  q.add_argument("--render",action="store_true");q.add_argument("--stage1-only",action="store_true")
  q.add_argument("--plan-bundle",type=Path);q.add_argument("--bundle-sha");q.add_argument("--relay-reference",type=Path);q.add_argument("--correction-source",type=Path);q.add_argument("--correction-sha");q.add_argument("--capture-correction-source",action="store_true")
  q.add_argument("--mode",choices=("headless","gui"),default="headless");q.add_argument("--gui",action="store_true",help="Alias for --mode gui");q.add_argument("--source-run",type=Path);q.add_argument("--stage1-owner",type=Path);q.add_argument("--stage1-owner-sha");q.add_argument("--approval",type=Path);q.add_argument("--approval-sha")
 q=s.add_parser("export",help="Accepted source→LeRobot, causal check or exact Cosmos contract");global_opts(q,resources=True,assets=True);scene_opts(q);q.set_defaults(cert_envs=None,render_envs=None,workers=None)
 q.add_argument("--owner-sha");q.add_argument("--manifest",type=Path);q.add_argument("--format",choices=("lerobot","verify","cosmos"),default="lerobot");q.add_argument("--source-run",type=Path);q.add_argument("--proof",type=Path);q.add_argument("--proof-sha");q.add_argument("--dataset",type=Path);q.add_argument("--causal12",action="store_true");q.add_argument("--data-profile",choices=("historical","causal12"),default="causal12")
 q=s.add_parser("train",help="Native checkpoint training recipes");global_opts(q,resources=True)
 q.add_argument("--updates",type=int);q.add_argument("--save-every-applied",type=int);q.add_argument("--model",choices=("act","diffusion","cosmos"),required=True);q.add_argument("--dataset",type=Path);q.add_argument("--manifest",type=Path);q.add_argument("--manifest-sha");q.add_argument("--backbone",type=Path);q.add_argument("--data-profile",choices=("historical","causal12","fresh"),default="fresh")
 q.add_argument("--seed",type=int,default=1000);q.add_argument("--workers",type=int,default=8);q.add_argument("--phys-batch",type=int,default=24);q.add_argument("--eff-batch",type=int,default=96);q.add_argument("--start-draws",type=int,default=0);q.add_argument("--target-draws",type=int,default=1792000);q.add_argument("--milestone-draws");q.add_argument("--resume",type=Path);q.add_argument("--resume-config",type=Path);q.add_argument("--start-step",type=int);q.add_argument("--gate-stop",type=int);q.add_argument("--stage",choices=("initial_12p5k","cont_16k","tail_32k"),default="initial_12p5k");q.add_argument("--batch-size",type=int,default=64);q.add_argument("--hub-cache",type=Path);q.add_argument("--cpu-receipt",type=Path);q.add_argument("--cpu-receipt-sha");q.set_defaults(vram_cap=28672,wall=3600)
 q=s.add_parser("evaluate",help="Actual checkpoint evaluation with unchanged strict/relaxed metrics");global_opts(q,resources=True,assets=True)
 q.add_argument("--model",choices=("act","diffusion","cosmos"),required=True);q.add_argument("--checkpoint",type=Path);q.add_argument("--lerobot-python",type=Path);q.add_argument("--split",choices=("dev4","dev8","locked40"),default="dev4");q.add_argument("--selection",type=Path);q.add_argument("--selection-sha");q.add_argument("--evidence-root",type=Path);q.add_argument("--diagnostic",action="store_true");q.add_argument("--dataset",type=Path);q.add_argument("--hub-cache",type=Path);q.add_argument("--qualification",type=Path);q.add_argument("--qualification-sha");q.add_argument("--approval",type=Path);q.add_argument("--approval-sha");q.set_defaults(vram_cap=28672,wall=3600)
 return p
def main(argv=None):
 raw=sys.argv[1:] if argv is None else argv
 a=build_parser().parse_args(raw);a._provided_options={x.split("=",1)[0] for x in raw if x.startswith("--")}
 if a.op=="describe":
  tid,desc,scope=TASKS[a.task]
  print(json.dumps({"task":a.task,"native_id":tid,"description":desc,"readiness":scope,"reference_rigid_handover":{"physics":"OVPhysX,60Hz", "control_hz":20,"motor":"ov_physx_fallback kp17.8/kd.60/3.35 Nm","cameras":["overview","left_wrist","right_wrist"],"resolution_hw":[480,480],"actions":"12 absolute joint targets in rad"},"configurable":["fresh seed range","CPU planner workers","certification/render worlds","camera preset/pose/resolution (new live qualification required)","task-specific scene overrides via native CPU planner"],"guide":"docs/FACTORY_CLI.md","task_guide":"docs/TASKS_AND_DEMO_WORKFLOW.md"},indent=2));return 0
 if a.op=="list":
  for key,(tid,desc,scope) in TASKS.items():print(f"{key:9} {tid or 'source adapter pending'}\n  {desc}\n  {scope}")
  return 0
 try:
  need(a.explicit_go==a.execute,"--execute and --explicit-go must be supplied together")
  if a.task!="box":need(not any(getattr(a,k,None) for k in ("box_source","robot_asset_root","code_sha","owner_sha")),"Box-only options cannot be used for a different task")
  if a.out is not None:need(not a.out.exists(),"Use a fresh --out path")
  maker={"view":make_view,"expert":make_generation,"generate":make_generation,"export":make_export,"train":make_train,"evaluate":make_evaluate}[a.op]
  q=maker(a)
  # Default dry-run prints literal owner call plus a distinct safe CPU check, no hidden launch.
  for k in ("check","execute"):
   cmd=q[k]
   if cmd:q[k+"_shell"]=f"CUDA_VISIBLE_DEVICES={'0' if k=='execute' and q['execute_gpu'] else "''"} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH={shlex.quote(str(ROOT/'src'))} "+shlex.join(cmd)
  print(json.dumps(q,indent=2),file=sys.stderr if a.check or a.execute else sys.stdout,flush=True)
  if not(a.check or a.execute):return 0
  cmd=q["execute" if a.execute else "check"]
  need(cmd is not None,"No admitted executable for this stage; inspect required artifacts/qualification before continuing")
  need(Path(cmd[0]).is_file(),"Selected --python executable missing")
  env=dict(os.environ,CUDA_VISIBLE_DEVICES="0" if a.execute and q["execute_gpu"] else "",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONPATH=str(ROOT/"src"),PYTHONDONTWRITEBYTECODE="1")
  os.chdir(ROOT);os.execve(cmd[0],cmd,env)
 except (Held,KeyError,ValueError,OSError) as e:
  print("HOLD: "+str(e),file=sys.stderr);return 4
if __name__=="__main__":raise SystemExit(main())
