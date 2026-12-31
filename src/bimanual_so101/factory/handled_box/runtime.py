"""Guarded source-specific actual diagnostic on the current factory kernel."""
from pathlib import Path
import json,numpy as np
from .bundle import need,sha
from scipy.spatial.transform import Rotation
def check_root_pose(actual_xyzw,expected,origin):
 v=np.asarray(actual_xyzw,dtype=np.float64);b=np.asarray(expected,dtype=np.float64);need(v.shape==(7,) and np.isfinite(v).all() and abs(np.linalg.norm(v[3:])-1.)<=1e-4,"invalid native root pose")
 pe=float(np.linalg.norm(v[:3]-np.asarray(origin)-b[:3,3]));ae=float(np.linalg.norm(Rotation.from_matrix(b[:3,:3].T@Rotation.from_quat(v[3:]).as_matrix()).as_rotvec())*180/np.pi);need(pe<=.001 and ae<=.15,"native root transform differs from calibrated plan");return {"native_xyzw":v.tolist(),"position_error_m":pe,"angle_error_deg":ae}
def check_contiguous_clock(prev,t):
 need(np.isfinite(prev) and np.isfinite(t) and abs(t-prev-1/120)<=1e-8,"noncontiguous actual physics clock")
def run_native(out,bundle,robot_asset_root,*,seed=0):
 import torch
 from isaaclab.app import launch_simulation
 from isaaclab.scene import InteractiveScene
 from isaaclab.sim import SimulationContext
 from .scene import build
 from .bundle import DYN,STATIC,PINS,BODIES
 from .source_reset import initialize_source_state0
 from bimanual_so101.data.batched_factory import _execute_guarded_task_stage1_batch,_resolve_gripper_body_idx,_measure_wrist_cam_clearances
 from .recording import DiagnosticRecorder,CAMERAS
 from bimanual_so101.core.dual_assets import build_asset_contract,make_calibrated_model
 from bimanual_so101.core.arm_layouts import arm_layout_base_matrices
 from bimanual_so101.core.task_contract import to_native_arm_targets,from_native_arm_state,STRICT_EFFORT_LIMIT_NM
 from bimanual_so101.sim.solver_guards import EXPECTED_KP,EXPECTED_KD
 from bimanual_so101.sim.newton_runtime import _to_numpy
 from bimanual_so101.sim.task_scene_builders import exact_task_contact_frames_batched_ov_physx
 from bimanual_so101.sim.contact_bridge import native_numpy,reorder_matrix
 from bimanual_so101.factory.task_evaluators import make_multi_object_frame
 from .evaluator import ReleaseBoxEval as BoxEval
 from .planner import plan_handled_box_episode
 STRADDLE_PLAN_SHA=PINS['plan.npz']
 ep=plan_handled_box_episode(bundle,seed=int(seed))
 cfg=build(bundle,robot_asset_root,enable_cameras=True);apply_grav=bool(cfg.motor_profile.apply_live_gravity_comp);model=cfg.model;ev=BoxEval(model,bundle,start_pos=ep['start_pos'],tapes=ep['tapes']);L,R=ev.bases
 home=np.tile(np.array([0.,-1.58,1.46,1.1,0.,0.]),2);steps=0;recorder=DiagnosticRecorder(out);last_measured=None;root_pose_readback=[];initial_object_pose_readback={};last_update_t=0.;dwell_t=[]
 try:
  with launch_simulation(cfg,{'headless':True,'visualizer':'none','device':'cuda:0','enable_cameras':True}):
   sim=SimulationContext(cfg.sim);scene=InteractiveScene(cfg.scene);sim.reset();la=scene['left_arm'];ra=scene['right_arm'];ln=list(la.joint_names);rn=list(ra.joint_names);li=_resolve_gripper_body_idx(la,'left_arm');ri=_resolve_gripper_body_idx(ra,'right_arm');origins=_to_numpy(scene.env_origins).astype(np.float64);objs={n:scene[cfg.object_attr_map[n]] for n in cfg.dynamic_prims};cams={n:scene[n] for n in CAMERAS}
   def check_base(stage):
    rows=[check_root_pose(_to_numpy(arm.data.root_link_pose_w)[0],ev.bases[i],origins[0]) for i,arm in enumerate((la,ra))];root_pose_readback.append({'stage':stage,'rows':rows})
   check_base('before_first_arm_write')
   source_state0=ep['state0']
   initial_object_pose_readback=initialize_source_state0(sim=sim,scene=scene,objs=objs,source_state0=source_state0,origins=origins,out=out)
   def reset_ev(i,fr):
    check_base('settled_before_first_control');ev.reset(fr)
   raw_update=ev.update
   def checked_update(fr):
    nonlocal last_update_t,dwell_t
    try:check_contiguous_clock(last_update_t,fr.t_s);last_update_t=fr.t_s
    except Exception as e:ev._fail(str(e));return
    raw_update(fr)
    if ev.place_run>0:
     if ev.place_run==1:dwell_t=[fr.t_s]
     else:dwell_t.append(fr.t_s)
    else:dwell_t=[]
   ev.update=checked_update
   # Only initial reset. No object pose writes after reset.
   ln0,rn0=to_native_arm_targets(home,ln,rn);lt=torch.as_tensor(ln0[None],dtype=torch.float32,device=scene.device);rt=torch.as_tensor(rn0[None],dtype=torch.float32,device=scene.device)
   la.write_joint_state_to_sim(lt,torch.zeros_like(lt));ra.write_joint_state_to_sim(rt,torch.zeros_like(rt));la.actuators.target_command.set_position_index(value=lt.clone());ra.actuators.target_command.set_position_index(value=rt.clone())
   scene.write_data_to_sim();sim.forward()
   def guard():
    return {k:_to_numpy(getattr(arm.data,a)).astype(np.float64) if hasattr(arm.data,a) else None for side,arm in [('l',la),('r',ra)] for k,a in [(side+'_q_cur','joint_pos'),(side+'_qd_cur','joint_vel'),(side+'_grav','gravity_compensation_forces'),(side+'_computed','computed_torque'),(side+'_applied','applied_torque')]}
   def write(sl,sr,sle,sre):
    if ev.last is not None and steps>=240 and (steps-240)%6==0 and len(recorder.rows)==(steps-240)//6:
     # Capture on the exact native pre-action state. No object writes and no physics step during render.
     tick_before=sim.get_physics_step_count();sim.render();frames={}
     for n,c in cams.items():
      c.update(dt=1/20,force_recompute=True);rgb=_to_numpy(c.data.output['rgb'][0,...,:3]);need(rgb.ndim==3 and rgb.shape[-1]==3 and np.isfinite(rgb).all(),'actual RGB '+n)
      if rgb.dtype!=np.uint8:rgb=np.clip(rgb*(255. if rgb.max()<=1. else 1.),0,255).astype(np.uint8)
      frames[n]=np.ascontiguousarray(rgb)
     need(sim.get_physics_step_count()==tick_before,'render advanced physics')
     st=guard();q=from_native_arm_state(st['l_q_cur'][0],st['r_q_cur'][0],ln,rn);qd=from_native_arm_state(st['l_qd_cur'][0],st['r_qd_cur'][0],ln,rn);target=from_native_arm_state(sl[0],sr[0],ln,rn)
     object_pre=[]
     for n in DYN:
      a=_to_numpy(objs[n].data.root_state_w)[0].astype(np.float64).copy();a[:3]-=origins[0];object_pre.append(a)
     recorder.capture(steps,frames,q,qd,target,np.stack(object_pre))
    for arm,t,e in ((la,sl,sle),(ra,sr,sre)):
     arm.actuators.target_command.set_position_index(value=torch.as_tensor(t.astype(np.float32),device=scene.device))
     if apply_grav:arm.actuators.target_command.set_effort_index(value=torch.as_tensor(e.astype(np.float32),device=scene.device))
    scene.write_data_to_sim()
   def step():
    nonlocal steps
    sim.step(render=False);scene.update(dt=1/120);steps+=1
   def read(ids,held,t):
    nonlocal last_measured
    if not ids:return {}
    g=guard();lclr,rclr=_measure_wrist_cam_clearances(la,ra,li,ri,origins,_to_numpy,table_z_m=0.)
    obj={n:_to_numpy(h.data.root_state_w)[0].astype(np.float64).copy() for n,h in objs.items()}
    for v in obj.values():v[:3]-=origins[0]
    pads,pairs,contacts,res=exact_task_contact_frames_batched_ov_physx(scene,ids,cfg.contact_bindings,dynamic_prims=cfg.dynamic_prims,static_prims=cfg.static_prims,num_envs=1)[0]
    b=next(v for v in cfg.contact_bindings if v.source=='Box');sensor=scene[b.name];cp=sensor.contact_view;envpath=str(scene.env_prim_paths[0]);raw=list(cp.filter_paths);raw=raw[0] if raw and isinstance(raw[0],(list,tuple)) else raw;paths=[str(z) for z in raw]
    mat=lambda data:reorder_matrix(b,np.asarray(native_numpy(data)).reshape(1,1,len(paths),3),paths,envpath)[0,0]
    nm=mat(sensor.data.normal_force_matrix_w);fm=mat(sensor.data.friction_force_matrix_w);vec=nm+fm;ti=b.partners.index('Shelf');ta=b.partners.index('Table');ev.load={'shelf_z':float(vec[ti,2]),'shelf_norm':float(np.linalg.norm(vec[ti])),'table_z':float(vec[ta,2]),'table_norm':float(np.linalg.norm(vec[ta]))}
    need(np.isfinite(vec).all(),'nonfinite force')
    a,b2=to_native_arm_targets(held[0],ln,rn);q=from_native_arm_state(g['l_q_cur'][0],g['r_q_cur'][0],ln,rn);tcp=np.stack([model.tcp_pose(q[:6],L),model.tcp_pose(q[6:],R)]);des=np.stack([model.tcp_pose(held[0,:6],L),model.tcp_pose(held[0,6:],R)]);wrist=np.stack([model.fk(q[:6],L)['wrist'][:3,3],model.fk(q[6:],R)['wrist'][:3,3]])
    fr=make_multi_object_frame(t_s=t,objects_xyzw=obj,left_names=ln,right_names=rn,left={'q':g['l_q_cur'][0],'qd':g['l_qd_cur'][0],'target':a,'effort':g['l_applied'][0],'gravity':g['l_grav'][0]},right={'q':g['r_q_cur'][0],'qd':g['r_qd_cur'][0],'target':b2,'effort':g['r_applied'][0],'gravity':g['r_grav'][0]},tcp=tcp,desired_tcp=des,wrist=wrist,object_pad_forces=pads,pair_forces=pairs,contacts=contacts,wrist_cam_clearance_m=(float(lclr[0]),float(rclr[0])),require_measured_kinematics=True)
    last_measured={'t_s':float(t),'phase':ev.phase,'objects':{n:v.tolist() for n,v in fr.objects.items()},'q':fr.q.tolist(),'qd':fr.qd.tolist(),'effort':fr.effort.tolist(),'held':fr.target.tolist(),'pads':{n:v.tolist() for n,v in fr.object_pad_forces.items()},'contacts':fr.contacts,'wrist_cam_clearance_m':fr.wrist_cam_clearance_m.tolist(),'support':ev.load.copy()}
    if ev.last is None:
     ev._base(fr);ev.reset_rows+=1
    return {0:(fr,obj,res)}
   res=_execute_guarded_task_stage1_batch(trajs=[ev.step_tape(0)],n_envs=1,b_sz=1,home_q_12=home,left_names=ln,right_names=rn,evaluators=[ev],reset_evaluator_fn=reset_ev,read_guard_state_fn=guard,write_targets_fn=write,step_sim_fn=step,read_obs_fn=read,req_objs=DYN,apply_grav=apply_grav,settle_ticks=240,decimation=6,control_hz=20,physics_hz=120,limit_nm=STRICT_EFFORT_LIMIT_NM,kp=EXPECTED_KP,kd=EXPECTED_KD,boundary_replan_hook={'has_pending':ev.pending,'replan':ev.advance},max_control_steps=1100,record_reset_evidence=True,record_prestep_evidence=True)
   dwell_span=float(dwell_t[-1]-dwell_t[0]) if len(dwell_t)>1 else 0.;actual_success=bool(ev.success and len(dwell_t)>=121 and dwell_span>=1.-1e-8 and res['guard_fail'][0] is None and len(root_pose_readback)==2 and len(initial_object_pose_readback)==21 and len(ev.release_events)==4 and ev.lower_support_run>=60)
   report={'seed':int(seed),'randomized':bool(ep['randomized']),'perturbation':ep['perturbation'],'payload_variant':'source_derived_all20_exact_hex_nuts','grasp_plan_variant':'source_derived_balanced_end_handles_centered_forward_v1','straddle_plan_sha256':STRADDLE_PLAN_SHA,'not_exact_airseai_benchmark':True,'adapted_payload_fixture_sha256':'2e02abc6fa684b091aaca2f7138644b414261d2e3b5e02f08b5b4ea6cfd1cd4a','payload_independent_parts':20,'loaded_mass_kg':.07514163522012579,'approved_handle_adaptation':True,'fixture_scope':'EXACT_CENTERED_FORWARD_SOURCE_NATIVE_REFERENCE_PASS','approved_stock_higher_shelf_adaptation':True,'source_box_start_m':ep['start_pos'].tolist(),'destination_shelf_top_m':[0.,0.,.12],'centered_forward_depth_transfer':True,'original_stock_mount_unchanged':True,'release_events':ev.release_events,'lower_support_run':ev.lower_support_run,'status':'PASS_NATIVE_DIAGNOSTIC_ONLY' if actual_success else 'HOLD_NATIVE_DIAGNOSTIC','native_score':actual_success,'not_certified_stage1':True,'no_export':True,'actual_physics_steps':steps,'guard_fail':res['guard_fail'],'guard_detail':res['guard_detail'],'phase':ev.phase,'failure':ev.failure,'evaluator':{'lifted':ev.lifted,'carried':ev.carried,'released':ev.released,'place_run':ev.place_run,'max_surface_m':ev.max_surface},'boundaries':ev.boundaries,'trace':ev.trace,'controls_executed':len(res['rec_a12'][0]),'reset_geometry_rows':ev.reset_rows,'last_measured':last_measured,'source_bundle_plan_sha256':STRADDLE_PLAN_SHA,'source_reference_native_receipt_sha256':PINS['prior_native_receipt.json'],'root_pose_readback':root_pose_readback,'initial_object_pose_readback':initial_object_pose_readback,'terminal_dwell_span_s':dwell_span,'actual_terminal_dwell_samples':len(dwell_t),'guard_metrics':{k:res[k] for k in ('max_res_n','max_ca_diff','torque_checks','closure_checks')}}
   recorder.close()
   report['three_camera_causal_diagnostic']=False
   if actual_success:
    try:
     meta=recorder.finish(res,steps,True);report['three_camera_causal_diagnostic']=True;report['camera_receipt_sha256']=sha(out/'diagnostic_camera_receipt.json');report['camera_rows']=meta['rows']
    except Exception as exc:report['camera_hold_reason']=str(exc)
   # A physical pass without complete cameras is not a three-camera diagnostic pass.
   report['status']='PASS_THREE_CAMERA_CAUSAL_SOURCE_DIAGNOSTIC_ONLY' if report['three_camera_causal_diagnostic'] else 'HOLD_THREE_CAMERA_SOURCE_DIAGNOSTIC'
   report['no_training_export']=True
   with (out/'receipt.json').open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
   return 0 if report['three_camera_causal_diagnostic'] else 2
 finally:
  recorder.close()
