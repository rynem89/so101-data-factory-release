#!/usr/bin/env python3
"""One source-specific N1 native handled-box diagnostic; no training export."""
import argparse,fcntl,hashlib,json,os,sys
from pathlib import Path
from bimanual_so101.factory.handled_box.bundle import SourceBundle,need,sha,PINS
ROOT=Path(__file__).resolve().parents[1]
def code_sha():
 names=['scripts/preview_handled_box_source.py','scripts/preview_native_scene.py','scripts/export_handled_box_source.py','scripts/run_handled_box_source.py','src/bimanual_so101/data/batched_factory.py','src/bimanual_so101/sim/gpu_guard.py','src/bimanual_so101/sim/task_scene_builders.py','src/bimanual_so101/sim/solver_guards.py','src/bimanual_so101/core/task_contract.py','src/bimanual_so101/data/lerobot_v3_exporter.py','src/bimanual_so101/sim/contact_bridge.py','src/bimanual_so101/sim/newton_runtime.py','src/bimanual_so101/sim/scene_adapter.py','src/bimanual_so101/sim/presets.py','src/bimanual_so101/core/dual_assets.py','src/bimanual_so101/core/so101_model.py','src/bimanual_so101/factory/task_evaluators.py','src/bimanual_so101/factory/quality_report.py']
 names += [p.relative_to(ROOT).as_posix() for p in (ROOT/'src/bimanual_so101/factory/handled_box').glob('*.py')]
 return hashlib.sha256(json.dumps({n:sha(ROOT/n) for n in sorted(names)},sort_keys=True,separators=(',',':')).encode()).hexdigest()
def offline():return os.environ.get('CUDA_VISIBLE_DEVICES')=='0' and all(os.environ.get(k)=='1' for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE'))
def main():
 p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
 g.add_argument('--preflight',action='store_true');g.add_argument('--execute',action='store_true');g.add_argument('--child',action='store_true',help=argparse.SUPPRESS)
 p.add_argument('--source',type=Path,required=True);p.add_argument('--robot-asset-root',type=Path,required=True);p.add_argument('--out',type=Path);p.add_argument('--explicit-go',action='store_true');p.add_argument('--code-sha')
 a=p.parse_args();bundle=SourceBundle.load(a.source);stamp=code_sha()
 if a.preflight:
  need(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU preflight requires CUDA_VISIBLE_DEVICES empty')
  from bimanual_so101.factory.handled_box.scene import build
  from bimanual_so101.factory.handled_box.evaluator import ReleaseBoxEval
  cfg=build(bundle,a.robot_asset_root,True);ev=ReleaseBoxEval(cfg.model,bundle)
  need(len(cfg.dynamic_prims)==21 and all(hasattr(cfg.scene,k) for k in ('overview','left_wrist','right_wrist')),'native scene inventory')
  print(json.dumps({'status':'CPU_EXACT_SOURCE_SCENE_PREFLIGHT_PASS_NATIVE_HOLD','code_sha256':stamp,'source_plan_sha256':PINS['plan.npz'],'dynamic_bodies':len(cfg.dynamic_prims),'contact_graph_pairs':sum(len(b.partners) for b in cfg.contact_bindings),'camera_keys':['overview','left_wrist','right_wrist'],'phase_counts':{n:len(x) for n,x in ev.tapes.items()},'no_training_export':True,**bundle.verify_reference()},indent=2));return 0
 need(a.explicit_go and offline() and a.code_sha==stamp and a.out is not None,'explicit offline source diagnostic and exact preflight code SHA required')
 out=a.out.resolve();need(not out.exists(),'fresh isolated output directory')
 if a.child:
  need(os.environ.get('SO101_OWNER_PID')==str(os.getppid()),'not retained native owner child')
  with open('/tmp/so101_gpu_verify.lock') as lock:
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:pass
   else:raise RuntimeError('canonical GPU owner lock not held')
  out.mkdir(parents=True);from bimanual_so101.factory.handled_box.runtime import run_native
  return run_native(out,bundle,a.robot_asset_root)
 from bimanual_so101.sim.gpu_guard import run_owned_gpu_subprocess
 receipt=out.with_suffix('.owner.json');log=out.with_suffix('.log');need(not receipt.exists() and not log.exists(),'fresh owner receipt required')
 out.parent.mkdir(parents=True,exist_ok=True)
 cmd=[sys.executable,'-B',str(Path(__file__).resolve()),'--child','--explicit-go','--code-sha',stamp,'--source',str(bundle.root),'--robot-asset-root',str(a.robot_asset_root.resolve()),'--out',str(out)]
 r=run_owned_gpu_subprocess(cmd,wall_s=600,cap_vram_mib=24576,lock_timeout_s=0,max_idle_vram_mib=5120,min_admission_ram_gib=24,hard_min_ram_gib=20,require_idle_release=True,require_offline=True,log_path=log)
 r.update(scope='one local source-specific N1 three-camera causal diagnostic; no generic Stage2 or training export',code_sha256=stamp,plan_sha256=PINS['plan.npz'],argv=cmd,capture_path=str(out),source_path=str(bundle.root),source_manifest_sha256=sha(bundle.root/'manifest.json'))
 try:
  need(r['cleanup_completed'] and r['pgid_reaped'] and r['post_idle_verified'],'native owner cleanup HOLD')
  q=out/'receipt.json';d=json.loads(q.read_text());r['native_receipt_sha256']=sha(q);r['native_score']=d['native_score'];r['three_camera_causal_diagnostic']=d['three_camera_causal_diagnostic'];r['reset_prewrite_sha256']=sha(out/'source_reset_prewrite.json');r['reset_postwrite_sha256']=sha(out/'source_reset_postwrite.json')
  need(r['status']=='pass' and r['exit_code']==0 and d['native_score'] and d['three_camera_causal_diagnostic'] and d['not_certified_stage1'] and d['no_training_export'],'native diagnostic HOLD')
  z=out/'diagnostic_camera_receipt.json';need(sha(z)==d['camera_receipt_sha256'],'camera receipt changed')
  meta=json.loads(z.read_text());need(meta['rows']==d['controls_executed'] and meta['not_lerobot_dataset'] and meta['no_training_export'] and sha(out/'diagnostic_frames.npz')==meta['frames_sha256'] and sha(out/'diagnostic_rgb_samples.npz')==meta['rgb_samples_sha256'],'diagnostic action receipt')
  for cam,v in meta['videos'].items():need(sha(out/(cam+'.mp4'))==v['sha256'],'diagnostic camera changed')
 except BaseException as exc:r.update(status='hold',diagnostic_error=repr(exc))
 with receipt.open('x') as f:json.dump(r,f,indent=2,allow_nan=False)
 print(json.dumps(r));return 0 if r['status']=='pass' else 4
if __name__=='__main__':raise SystemExit(main())
