#!/usr/bin/env python3
"""Multi-seed guarded N1 native handled-box runner (single demo or cohort + optional LeRobot export)."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
from bimanual_so101.factory.handled_box.bundle import SourceBundle,need,sha,PINS
ROOT=Path(__file__).resolve().parents[1]
def resolve_default_robot_asset_root(explicit):
 if explicit is not None:return Path(explicit).expanduser().resolve()
 env=os.environ.get('SO101_ASSET_ROOT')
 if env:return Path(env).expanduser().resolve()
 raise RuntimeError('Supply --robot-asset-root (or set SO101_ASSET_ROOT) with local licensed dual robot assets.')
def resolve_default_box_source(explicit,robot_asset_root):
 if explicit is not None:return Path(explicit).expanduser().resolve()
 for cand in (os.environ.get('SO101_BOX_SOURCE'), str(robot_asset_root/'handled_box_source'), str(ROOT/'assets/handled_box_source')):
  if cand and (Path(cand).expanduser()/'manifest.json').is_file():return Path(cand).expanduser().resolve()
 raise RuntimeError('Supply --source (or set SO101_BOX_SOURCE) with the handled box source bundle.')
def code_sha():
 names=['scripts/preview_handled_box_source.py','scripts/preview_native_scene.py','scripts/export_handled_box_source.py','scripts/run_handled_box_source.py','src/bimanual_so101/data/batched_factory.py','src/bimanual_so101/sim/gpu_guard.py','src/bimanual_so101/sim/task_scene_builders.py','src/bimanual_so101/sim/solver_guards.py','src/bimanual_so101/core/task_contract.py','src/bimanual_so101/data/lerobot_v3_exporter.py','src/bimanual_so101/sim/contact_bridge.py','src/bimanual_so101/sim/newton_runtime.py','src/bimanual_so101/sim/scene_adapter.py','src/bimanual_so101/sim/presets.py','src/bimanual_so101/core/dual_assets.py','src/bimanual_so101/core/so101_model.py','src/bimanual_so101/factory/task_evaluators.py','src/bimanual_so101/factory/quality_report.py']
 names += [p.relative_to(ROOT).as_posix() for p in (ROOT/'src/bimanual_so101/factory/handled_box').glob('*.py')]
 return hashlib.sha256(json.dumps({n:sha(ROOT/n) for n in sorted(names)},sort_keys=True,separators=(',',':')).encode()).hexdigest()
def offline():return os.environ.get('CUDA_VISIBLE_DEVICES')=='0' and all(os.environ.get(k)=='1' for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE'))
def main():
 p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
 g.add_argument('--preflight',action='store_true');g.add_argument('--execute',action='store_true');g.add_argument('--child',action='store_true',help=argparse.SUPPRESS)
 p.add_argument('--source',type=Path,default=None);p.add_argument('--robot-asset-root',type=Path,default=None);p.add_argument('--out',type=Path);p.add_argument('--explicit-go',action='store_true');p.add_argument('--code-sha')
 p.add_argument('--seed',type=int,default=0);p.add_argument('--count',type=int,default=1);p.add_argument('--workers',type=int,default=1);p.add_argument('--export-lerobot',action='store_true')
 a=p.parse_args();need(a.seed>=0 and 1<=a.count<=1000 and 1<=a.workers<=12,'valid seed/count/workers required')
 robot_root=resolve_default_robot_asset_root(a.robot_asset_root);src_path=resolve_default_box_source(a.source,robot_root)
 bundle=SourceBundle.load(src_path);stamp=code_sha()
 if a.preflight:
  need(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU preflight requires CUDA_VISIBLE_DEVICES empty')
  from bimanual_so101.factory.handled_box.scene import build
  from bimanual_so101.factory.handled_box.evaluator import ReleaseBoxEval
  from bimanual_so101.factory.handled_box.planner import plan_handled_box_cohort
  episodes=plan_handled_box_cohort(bundle,a.seed,a.count)
  cfg=build(bundle,robot_root,True);ev=ReleaseBoxEval(cfg.model,bundle,start_pos=episodes[0]['start_pos'],tapes=episodes[0]['tapes'])
  need(len(cfg.dynamic_prims)==21 and all(hasattr(cfg.scene,k) for k in ('overview','left_wrist','right_wrist')),'native scene inventory')
  print(json.dumps({'status':'CPU_HANDLED_BOX_PREFLIGHT_PASS','code_sha256':stamp,'source_plan_sha256':PINS['plan.npz'],'seed_base':int(a.seed),'count':int(a.count),'seeds':[e['seed'] for e in episodes],'export_lerobot':bool(a.export_lerobot),'dynamic_bodies':len(cfg.dynamic_prims),'contact_graph_pairs':sum(len(b.partners) for b in cfg.contact_bindings),'camera_keys':['overview','left_wrist','right_wrist'],'phase_counts':{n:len(x) for n,x in ev.tapes.items()},'no_training_export':not a.export_lerobot,**bundle.verify_reference()},indent=2));return 0
 eff_sha=stamp if a.code_sha is None else a.code_sha
 need(a.explicit_go and offline() and eff_sha==stamp and a.out is not None,'explicit offline source execution and matching code SHA required')
 out=a.out.resolve();need(not out.exists(),'fresh isolated output directory')
 if a.child:
  from bimanual_so101.core.file_lock import default_gpu_lock_path, is_file_locked
  from bimanual_so101.core.ownership import check_canonical_owner_pid
  owner_ok,owner_diag=check_canonical_owner_pid('SO101_OWNER_PID')
  need(owner_ok,f'not retained native owner child: {json.dumps(owner_diag,sort_keys=True)}')
  if not is_file_locked(default_gpu_lock_path()):
   raise RuntimeError('canonical GPU owner lock not held')
  out.mkdir(parents=True);from bimanual_so101.factory.handled_box.runtime import run_native
  return run_native(out,bundle,robot_root,seed=a.seed)
 from bimanual_so101.sim.gpu_guard import run_owned_gpu_subprocess
 if a.count > 1:
  out.mkdir(parents=True,exist_ok=False)
  episodes=[];accepted=0;rejected=0
  for k in range(a.count):
   s=int(a.seed)+k;ep_dir=out/f'ep_{k:03d}_seed{s}';ep_rcpt=ep_dir.with_suffix('.owner.json');ep_log=ep_dir.with_suffix('.log')
   cmd=[sys.executable,'-B',str(Path(__file__).resolve()),'--child','--explicit-go','--code-sha',stamp,'--source',str(bundle.root),'--robot-asset-root',str(robot_root),'--seed',str(s),'--out',str(ep_dir)]
   r=run_owned_gpu_subprocess(cmd,wall_s=600,cap_vram_mib=24576,lock_timeout_s=0,max_idle_vram_mib=5120,min_admission_ram_gib=24,hard_min_ram_gib=20,require_idle_release=True,require_offline=True,log_path=ep_log)
   r.update(seed=s,episode_index=k,code_sha256=stamp,plan_sha256=PINS['plan.npz'],argv=cmd,capture_path=str(ep_dir),source_path=str(bundle.root),source_manifest_sha256=sha(bundle.root/'manifest.json'))
   try:
    need(r['cleanup_completed'] and r['pgid_reaped'] and r['post_idle_verified'],'native owner cleanup HOLD')
    q=ep_dir/'receipt.json';d=json.loads(q.read_text());r['native_receipt_sha256']=sha(q);r['native_score']=d['native_score'];r['three_camera_causal_diagnostic']=d['three_camera_causal_diagnostic'];r['reset_prewrite_sha256']=sha(ep_dir/'source_reset_prewrite.json');r['reset_postwrite_sha256']=sha(ep_dir/'source_reset_postwrite.json')
    need(r['status']=='pass' and r['exit_code']==0 and d['native_score'] and d['three_camera_causal_diagnostic'],'native episode HOLD')
    z=ep_dir/'diagnostic_camera_receipt.json';need(sha(z)==d['camera_receipt_sha256'],'camera receipt changed')
    meta=json.loads(z.read_text());need(meta['rows']==d['controls_executed'] and sha(ep_dir/'diagnostic_frames.npz')==meta['frames_sha256'] and sha(ep_dir/'diagnostic_rgb_samples.npz')==meta['rgb_samples_sha256'],'diagnostic action receipt')
    for cam,v in meta['videos'].items():need(sha(ep_dir/(cam+'.mp4'))==v['sha256'],'diagnostic camera changed')
    accepted+=1
   except BaseException as exc:
    r.update(status='hold',diagnostic_error=repr(exc));rejected+=1
   with ep_rcpt.open('x') as f:json.dump(r,f,indent=2,allow_nan=False)
   episodes.append({'episode_index':k,'seed':s,'status':r['status'],'capture_dir':str(ep_dir),'owner_path':str(ep_rcpt),'owner_sha256':sha(ep_rcpt)})
  cohort={'schema':'handled_box_cohort_receipt_v1','status':'pass' if accepted>0 else 'hold','task_id':'handled_loaded_box_source_v1','seed_base':int(a.seed),'attempted_count':int(a.count),'accepted_count':accepted,'rejected_count':rejected,'code_sha256':stamp,'source_path':str(bundle.root),'source_manifest_sha256':sha(bundle.root/'manifest.json'),'episodes':episodes}
  with (out/'box_cohort_receipt.json').open('x') as f:json.dump(cohort,f,indent=2,allow_nan=False)
  with (out/'owner_receipt.json').open('x') as f:json.dump({'status':cohort['status'],'task_id':'handled_loaded_box_source_v1','attempted_count':int(a.count),'accepted_count':accepted,'rejected_count':rejected,'cohort_receipt_sha256':sha(out/'box_cohort_receipt.json')},f,indent=2,allow_nan=False)
  if a.export_lerobot and accepted>0:
   exp_env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=str(ROOT/'src'))
   subprocess.run([sys.executable,'-B',str(ROOT/'scripts/export_handled_box_source.py'),'--capture',str(out),'--out',str(out/'export'),'--explicit-go'],env=exp_env,check=True)
  print(json.dumps(cohort,indent=2));return 0 if accepted>0 else 4
 receipt=out.with_suffix('.owner.json');log=out.with_suffix('.log');need(not receipt.exists() and not log.exists(),'fresh owner receipt required')
 out.parent.mkdir(parents=True,exist_ok=True)
 cmd=[sys.executable,'-B',str(Path(__file__).resolve()),'--child','--explicit-go','--code-sha',stamp,'--source',str(bundle.root),'--robot-asset-root',str(robot_root),'--seed',str(a.seed),'--out',str(out)]
 r=run_owned_gpu_subprocess(cmd,wall_s=600,cap_vram_mib=24576,lock_timeout_s=0,max_idle_vram_mib=5120,min_admission_ram_gib=24,hard_min_ram_gib=20,require_idle_release=True,require_offline=True,log_path=log)
 r.update(seed=int(a.seed),scope='guarded N1 three-camera causal handled-box capture',code_sha256=stamp,plan_sha256=PINS['plan.npz'],argv=cmd,capture_path=str(out),source_path=str(bundle.root),source_manifest_sha256=sha(bundle.root/'manifest.json'))
 try:
  need(r['cleanup_completed'] and r['pgid_reaped'] and r['post_idle_verified'],'native owner cleanup HOLD')
  q=out/'receipt.json';d=json.loads(q.read_text());r['native_receipt_sha256']=sha(q);r['native_score']=d['native_score'];r['three_camera_causal_diagnostic']=d['three_camera_causal_diagnostic'];r['reset_prewrite_sha256']=sha(out/'source_reset_prewrite.json');r['reset_postwrite_sha256']=sha(out/'source_reset_postwrite.json')
  need(r['status']=='pass' and r['exit_code']==0 and d['native_score'] and d['three_camera_causal_diagnostic'] and d['not_certified_stage1'] and d['no_training_export'],'native diagnostic HOLD')
  z=out/'diagnostic_camera_receipt.json';need(sha(z)==d['camera_receipt_sha256'],'camera receipt changed')
  meta=json.loads(z.read_text());need(meta['rows']==d['controls_executed'] and meta['not_lerobot_dataset'] and meta['no_training_export'] and sha(out/'diagnostic_frames.npz')==meta['frames_sha256'] and sha(out/'diagnostic_rgb_samples.npz')==meta['rgb_samples_sha256'],'diagnostic action receipt')
  for cam,v in meta['videos'].items():need(sha(out/(cam+'.mp4'))==v['sha256'],'diagnostic camera changed')
 except BaseException as exc:r.update(status='hold',diagnostic_error=repr(exc))
 with receipt.open('x') as f:json.dump(r,f,indent=2,allow_nan=False)
 if a.export_lerobot and r['status']=='pass':
  exp_env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=str(ROOT/'src'))
  subprocess.run([sys.executable,'-B',str(ROOT/'scripts/export_handled_box_source.py'),'--capture',str(out),'--owner',str(receipt),'--owner-sha',sha(receipt),'--out',str(out/'export'),'--explicit-go'],env=exp_env,check=True)
 print(json.dumps(r));return 0 if r['status']=='pass' else 4
if __name__=='__main__':raise SystemExit(main())
