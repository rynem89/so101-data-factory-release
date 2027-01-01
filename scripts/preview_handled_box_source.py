#!/usr/bin/env python3
"""Exact centered forward loaded-box static native inspector. No settle, physics step, expert or dataset."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
from bimanual_so101.factory.handled_box.bundle import SourceBundle,need,sha,PINS,DYN,STATIC,HOME
from bimanual_so101.factory.handled_box.scene import START
from bimanual_so101.factory.handled_box.evaluator import GOAL
from run_handled_box_source import code_sha,resolve_default_box_source,resolve_default_robot_asset_root
import preview_native_scene as v
VIEW_CHOICES=('perspective',*v.SENSOR_KEYS)
SOURCE_SHA=PINS['prior_native_receipt.json']

def verify_inspector(a):
 robot_root=resolve_default_robot_asset_root(a.robot_asset_root);src_path=resolve_default_box_source(a.source,robot_root)
 bundle=SourceBundle.load(src_path);stamp=code_sha();need(a.code_sha is None or a.code_sha==stamp,'external preview code digest mismatch');return bundle,stamp,robot_root

def exact_scene_inventory(cfg):
 import numpy as np
 keys=set(vars(cfg.scene));need(cfg.dynamic_prims==DYN and cfg.static_prims==STATIC and len(DYN)==21 and cfg.scene.num_envs==1,'exact source body inventory')
 need(not any('park' in n.lower() or 'storage' in n.lower() or 'distractor' in n.lower() for n in keys),'unapproved source storage/distractor')
 need(tuple(cfg.scene.left_arm.init_state.pos)==(-.18,-.28,.12) and tuple(cfg.scene.right_arm.init_state.pos)==(.18,-.28,.12),'stock loaded-box mounts changed')
 need(np.array_equal(cfg.scene.box.init_state.pos,START) and np.array_equal(cfg.scene.shelf.init_state.pos,[*GOAL[:2],0.]) and cfg.scene.shelf.init_state.rot==(0.,0.,0.,1.),'source centered-forward placement changed')
 visibility={n.lower():True for n in (*DYN,*STATIC)};paths={n.lower():n for n in (*DYN,*STATIC)}
 for n in visibility:
  a=getattr(cfg.scene,n);need(a.spawn.visible is True and str(a.prim_path)=='{ENV_REGEX_NS}/'+paths[n],'source visible asset mismatch '+n)
 return {'profile':'exact_source_workspace_all_bodies_visible_no_storage','expected_visible':visibility,'native_prim_leaf_by_scene_key':paths,'physics_unchanged':True}

def build(bundle,robot_asset_root):
 from bimanual_so101.factory.handled_box.scene import build as source_build
 from isaaclab.visualizers.visualizer_cfg import VisualizerCfg,WindowCfg
 from isaaclab_visualizers.newton import NewtonGLBackendCfg
 cfg=source_build(bundle,robot_asset_root,enable_cameras=True);before=v.sensor_config_evidence(cfg.scene);vis=exact_scene_inventory(cfg)
 cfg.sim.visualizer_cfgs=[VisualizerCfg(backend=NewtonGLBackendCfg(initial_renderer='rtx',rtx_camera=True,enable_picking=False),eye=v.VIEW_EYE,lookat=v.VIEW_TARGET,focal_length=v.VIEW_FOCAL_MM,window=WindowCfg(size=v.VIEW_SIZE))]
 need(v.sensor_config_evidence(cfg.scene)==before,'original policy sensor changed by the inspector')
 return cfg,{'headless':False,'visualizer':'newton_rtx','device':'cuda:0','enable_cameras':True},before,vis

def plan(bundle,robot_asset_root):
 from isaaclab.app.sim_launcher import validate_launch
 cfg,kwargs,sensor,vis=build(bundle,robot_asset_root);_,kit=validate_launch(cfg,kwargs);view=cfg.sim.visualizer_cfgs[0];backend=view.backend
 need(not kit and type(cfg.sim.physics).__name__=='OvPhysxCfg' and backend.initial_renderer=='rtx' and backend.rtx_camera_path and not backend.enable_picking,'native kitless no picking')
 camera=getattr(cfg.scene,backend.rtx_camera_path.rsplit('/',1)[-1]);need(tuple(camera.offset.pos)==v.VIEW_EYE and tuple(view.lookat)==v.VIEW_TARGET and abs(camera.spawn.focal_length-v.VIEW_FOCAL_MM)<1e-8,'independent viewport framing')
 need(v.sensor_config_evidence(cfg.scene)==sensor,'launcher changed original sensor configuration')
 return {'status':'CPU_EXACT_STATIC_FORWARD_BOX_PREFLIGHT_NATIVE_HOLD','source_reference_sha256':SOURCE_SHA,'box_start_m':START.tolist(),'shelf_top_m':GOAL.tolist(),'stock_arm_mounts_unchanged':True,'body_count':len(bundle.state0()),'loose_parts':20,'no_storage_artifacts':True,'visibility':vis,'view_eye_m':list(v.VIEW_EYE),'view_target_m':list(v.VIEW_TARGET),'view_hw':[camera.height,camera.width],'three_original_sensors':sensor,'no_physics_step':True,'no_expert_actions':True,'no_demo_or_dataset':True,'native_window_verified':False}

def readback(scene):
 import numpy as np
 from bimanual_so101.core.task_contract import from_native_arm_state
 from bimanual_so101.sim.newton_runtime import _to_numpy
 from bimanual_so101.factory.handled_box.source_reset import direct_state
 la,ra=scene['left_arm'],scene['right_arm'];orig=_to_numpy(scene.env_origins)[0]
 q=from_native_arm_state(_to_numpy(la.data.joint_pos)[0],_to_numpy(ra.data.joint_pos)[0],la.joint_names,ra.joint_names);qd=from_native_arm_state(_to_numpy(la.data.joint_vel)[0],_to_numpy(ra.data.joint_vel)[0],la.joint_names,ra.joint_names)
 roots=[_to_numpy(arm.data.root_link_pose_w)[0].astype(float).tolist() for arm in (la,ra)];out={}
 for n in (*DYN,'Shelf'):
  z=direct_state(scene[n.lower()]);z[:3]-=orig;need(z.shape==(13,) and np.isfinite(z).all(),'actual static body readback '+n);out[n.lower()]={'pose_local_xyz_xyzw':z[:7].tolist(),'com_velocity':z[7:].tolist()}
 return {'actual_q12':q.tolist(),'actual_qd12':qd.tolist(),'actual_objects':out,'actual_arm_root_world_xyzw':roots}

def same_readback(old,new):
 import numpy as np
 need(np.max(np.abs(np.asarray(old['actual_q12'])-new['actual_q12']))<1e-5 and np.max(np.abs(np.asarray(old['actual_qd12'])-new['actual_qd12']))<1e-5,'static q or qd moved')
 for x,y in zip(old['actual_arm_root_world_xyzw'],new['actual_arm_root_world_xyzw'],strict=True):
  x=np.asarray(x);y=np.asarray(y);need(np.linalg.norm(x[:3]-y[:3])<1e-5 and min(np.linalg.norm(x[3:]-y[3:]),np.linalg.norm(x[3:]+y[3:]))<1e-5,'static arm mount moved')
 need(set(old['actual_objects'])==set(new['actual_objects']) and len(old['actual_objects'])==22,'static body inventory changed')
 for n,a in old['actual_objects'].items():
  b=new['actual_objects'][n];x=np.asarray(a['pose_local_xyz_xyzw']);y=np.asarray(b['pose_local_xyz_xyzw']);need(np.linalg.norm(x[:3]-y[:3])<1e-5 and min(np.linalg.norm(x[3:]-y[3:]),np.linalg.norm(x[3:]+y[3:]))<1e-5 and np.max(np.abs(np.asarray(a['com_velocity'])-b['com_velocity']))<1e-5,'static body moved '+n)
 return True

def initialize(scene,sim,cfg,bundle,out,seed=0):
 import numpy as np,torch
 from bimanual_so101.core.task_contract import to_native_arm_targets
 from bimanual_so101.sim.newton_runtime import _to_numpy
 from bimanual_so101.factory.handled_box.source_reset import initialize_source_state0,compare
 from bimanual_so101.factory.handled_box.runtime import check_root_pose
 from bimanual_so101.factory.handled_box.planner import plan_handled_box_episode
 need(sim.get_physics_step_count()==0,'preview after counted physics')
 ep=plan_handled_box_episode(bundle,seed=int(seed));st0=ep['state0']
 _,bases,_=bundle.plan();orig=_to_numpy(scene.env_origins).astype(np.float64);la,ra=scene['left_arm'],scene['right_arm'];roots=[check_root_pose(_to_numpy(arm.data.root_link_pose_w)[0],bases[i],orig[0]) for i,arm in enumerate((la,ra))]
 actual_reset=initialize_source_state0(sim=sim,scene=scene,objs={n:scene[n.lower()] for n in DYN},source_state0=st0,origins=orig,out=out)
 # Same single authorized home initialization as sealed physical source; never expert actions.
 for arm,target in zip((la,ra),to_native_arm_targets(HOME,la.joint_names,ra.joint_names),strict=True):
  q=torch.as_tensor(target[None],dtype=torch.float32,device=scene.device);arm.write_joint_state_to_sim(q,torch.zeros_like(q));arm.actuators.target_command.set_position_index(value=q.clone())
 scene.write_data_to_sim();sim.forward();need(sim.get_physics_step_count()==0,'static initialization stepped physics')
 actual=readback(scene);need(np.max(np.abs(np.asarray(actual['actual_q12'])-HOME))<1e-5 and np.max(np.abs(actual['actual_qd12']))<1e-5,'actual folded home mismatch')
 for n,vv in st0.items():
  a=actual['actual_objects'][n.lower()];need(compare(np.r_[a['pose_local_xyz_xyzw'],a['com_velocity']],np.r_[vv[:3],vv[[4,5,6,3]],np.zeros(6)])['pass'],'actual source after home init mismatch '+n)
 shelf=actual['actual_objects']['shelf'];need(compare(np.r_[shelf['pose_local_xyz_xyzw'],shelf['com_velocity']],np.r_[GOAL[:2],0.,0.,0.,0.,1.,np.zeros(6)])['pass'],'actual shelf origin mismatch')
 return {**actual,'seed':int(seed),'source_reset_actual_all21':actual_reset,'actual_roots':roots,'physics_steps_during_layout':0,'box_start_m':ep['start_pos'].tolist(),'shelf_top_m':GOAL.tolist(),'source_reference_sha256':SOURCE_SHA,'no_physics_settle':True,'no_expert_actions':True,'no_demo_or_dataset':True}

def worker(a):
 from bimanual_so101.core.file_lock import default_gpu_lock_path, is_file_locked
 from bimanual_so101.core.ownership import check_canonical_owner_pid
 owner_ok,owner_diag=check_canonical_owner_pid('SO101_OWNER_PID')
 bundle,stamp,robot_root=verify_inspector(a);need(a.code_sha==stamp and owner_ok and os.environ.get('CUDA_VISIBLE_DEVICES')=='0' and all(os.environ.get(k)=='1' for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE')),f'canonical offline owner required: {json.dumps(owner_diag,sort_keys=True)}')
 if not is_file_locked(default_gpu_lock_path()):
  raise RuntimeError('canonical owner lock not held')
 from isaaclab.app import launch_simulation
 from isaaclab.scene import InteractiveScene
 from isaaclab.sim import SimulationContext
 cfg,kwargs,sensor,vis=build(bundle,robot_root);frames=0
 with launch_simulation(cfg,kwargs):
  sim=SimulationContext(cfg.sim);scene=InteractiveScene(cfg.scene);sim.reset();need(sim.get_physics_step_count()==0,'static native scene unexpectedly stepped');reset=initialize(scene,sim,cfg,bundle,a.out,seed=a.seed);reset['visibility']=v.verify_storage_visibility(sim.stage,scene.env_prim_paths[0],vis);need(sim.get_physics_step_count()==0,'source visibility read stepped')
  rp=a.out/'configured_layout_evidence.json';rp.write_text(json.dumps(reset,indent=2));views=[x for x in sim.visualizers if type(x).__name__=='NewtonGLVisualizer'];need(len(views)==1,'actual native viewer missing');viz=views[0];v.configure_viewer_controls(viz._viewer,False);start_frame=int(viz._viewer._frame_count)
  deadline=time.monotonic()+a.display_seconds;proof=None;sp=None
  while sim.is_running() and time.monotonic()<deadline:
   sim.render();need(sim.get_physics_step_count()==0,'preview render stepped physics');frames+=1
   if proof is None and viz.is_running() and viz._viewer._frame_count>start_frame and not viz._viewer.gui._loading_splash_active:
    proof,rgb=v.live_window_evidence(sim,viz,start_frame,False);proof['frame_file_sha256']=v.save_rgb_ppm(a.out/'actual_native_viewer_frame.ppm',rgb);proof['configured_layout_evidence_sha256']=sha(rp);(a.out/'window_live_evidence.json').write_text(json.dumps(proof,indent=2));sp=v.capture_initial_sensors(sim,scene,a.out,0,sensor);sp['configured_layout_evidence_sha256']=sha(rp);sp['native_reset_state_unchanged']=same_readback(reset,readback(scene))
    if a.view!='perspective':sp['native_selection']=v.select_native_sensor(sim,viz,scene,a.view,sp['rows'],0)
    (a.out/'sensor_capture_evidence.json').write_text(json.dumps(sp,indent=2));deadline=time.monotonic()+a.display_seconds
   time.sleep(.03)
  need(frames>0 and proof is not None and sp is not None and sim.get_physics_step_count()==0,'actual native window or cameras missing');same_readback(reset,readback(scene))
 (a.out/'preview_worker.json').write_text(json.dumps({'status':'PASS_NATIVE_STATIC_FORWARD_BOX_VIEWER_ONLY','physics_steps_after_reset':0,'no_demo_or_dataset':True,'no_expert_actions':True,'render_updates':frames,'window_sha256':sha(a.out/'window_live_evidence.json'),'sensor_sha256':sha(a.out/'sensor_capture_evidence.json'),'source_reference_sha256':SOURCE_SHA,'preview_code_sha256':stamp,'source_manifest_sha256':sha(bundle.root/'manifest.json')}));return 0

def validate_worker(out,view,sealed,source_manifest_sha):
 w=json.loads((out/'preview_worker.json').read_text());r=json.loads((out/'configured_layout_evidence.json').read_text());p=json.loads((out/'window_live_evidence.json').read_text());s=json.loads((out/'sensor_capture_evidence.json').read_text())
 need(w['status']=='PASS_NATIVE_STATIC_FORWARD_BOX_VIEWER_ONLY' and w['source_reference_sha256']==SOURCE_SHA and w['preview_code_sha256']==sealed and w['source_manifest_sha256']==source_manifest_sha and w['physics_steps_after_reset']==0 and w['no_demo_or_dataset'] and w['no_expert_actions'],'native preview scope')
 need(w['window_sha256']==sha(out/'window_live_evidence.json') and w['sensor_sha256']==sha(out/'sensor_capture_evidence.json') and p['frame_file_sha256']==sha(out/'actual_native_viewer_frame.ppm') and p['configured_layout_evidence_sha256']==s['configured_layout_evidence_sha256']==sha(out/'configured_layout_evidence.json'),'native artifact identity mismatch')
 need(r['source_reference_sha256']==SOURCE_SHA and r['physics_steps_during_layout']==0 and r['no_expert_actions'] and len(r['source_reset_actual_all21'])==21 and len(r['actual_objects'])==22 and r['visibility']['verified_usd_visibility_and_collision'] and len(r['visibility']['actual'])==25 and all(z['visible'] and z['collision_prims'] for z in r['visibility']['actual'].values()),'exact box/all20/shelf/no storage evidence')
 need(p['x11_mapped'] and p['rtx_rendering'] and not p['picking_enabled'] and not p['runtime_headless'] and p['native_full_window_scene'] and not p['viewer_show_controls'] and not p['loading_overlay'],'native clean window evidence')
 rows=s['rows'];need(s['no_physics_steps'] and s['same_initial_camera_pose_and_intrinsics'] and s['native_reset_state_unchanged'] and set(rows)==set(v.SENSOR_KEYS) and len({x['pixel_sha256'] for x in rows.values()})==3,'actual three native sensor proof')
 for n,x in rows.items():need(x['path']==n+'.ppm' and sha(out/x['path'])==x['sha256'] and x['shape_hw']==list(v.SENSOR_HW) and x['frame_after']>x['frame_before'],'actual camera evidence '+n)
 if view!='perspective':z=s['native_selection'];need(z['selected_view']==view and z['source_identity_verified'] and z['pose_unchanged_at_selection'] and z['no_physics_steps'],'native requested camera selection')
 return True

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--view',choices=VIEW_CHOICES,default='perspective');p.add_argument('--source',type=Path,default=None);p.add_argument('--robot-asset-root',type=Path,default=None);p.add_argument('--seed',type=int,default=0);p.add_argument('--code-sha');p.add_argument('--out',type=Path);p.add_argument('--display-seconds',type=int,default=20);p.add_argument('--wall-s',type=int,default=150);p.add_argument('--max-idle-vram-mib',type=int,choices=(4096,5120),default=4096);p.add_argument('--execute',action='store_true');p.add_argument('--explicit-go',action='store_true');p.add_argument('--_worker',action='store_true',help=argparse.SUPPRESS);a=p.parse_args();bundle,stamp,robot_root=verify_inspector(a);need(a.seed>=0 and 5<=a.display_seconds<=120 and a.display_seconds+30<=a.wall_s<=300,'bounded preview duration')
 if a._worker:need(a.out and a.out.is_dir(),'owned output folder required');return worker(a)
 if not a.execute:need(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU preflight only');print(json.dumps({**plan(bundle,robot_root),'seed':int(a.seed),'code_sha256':stamp,'source_manifest_sha256':sha(bundle.root/'manifest.json')},indent=2));return 0
 eff_sha=stamp if a.code_sha is None else a.code_sha
 need(eff_sha==stamp and a.explicit_go and os.environ.get('CUDA_VISIBLE_DEVICES')=='0' and all(os.environ.get(k)=='1' for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE')) and os.environ.get('DISPLAY'),'explicit offline exact-code local X11 viewer')
 need(a.out is not None and not a.out.exists(),'fresh isolated output only');a.out=a.out.resolve();a.out.mkdir(parents=True);from bimanual_so101.sim.gpu_guard import run_owned_gpu_subprocess
 cmd=[sys.executable,'-B',str(Path(__file__).resolve()),'--_worker',*sys.argv[1:]];r=run_owned_gpu_subprocess(cmd,wall_s=a.wall_s,cap_vram_mib=24576,max_idle_vram_mib=a.max_idle_vram_mib,min_admission_ram_gib=24,hard_min_ram_gib=20,lock_timeout_s=0,require_idle_release=True,require_offline=True,log_path=a.out/'preview_worker.log');ok=False
 try:need(r['status']=='pass' and r['exit_code']==0 and r['cleanup_completed'] and r['pgid_reaped'] and r['post_idle_verified'],'owner cleanup HOLD');ok=validate_worker(a.out,a.view,stamp,sha(bundle.root/'manifest.json'))
 except BaseException as exc:r['verification_error']=repr(exc)
 (a.out/'owner_receipt.json').write_text(json.dumps({'status':'pass' if ok else 'HOLD','guard':r,'source_reference_sha256':SOURCE_SHA,'preview_code_sha256':stamp,'source_manifest_sha256':sha(bundle.root/'manifest.json'),'scope':'STATIC_FORWARD_BOX_ONLY_NO_PHYSICS_OR_EXPERT','argv':cmd},indent=2));return 0 if ok else 4
if __name__=='__main__':raise SystemExit(main())
