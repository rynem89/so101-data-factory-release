"""Actual native evaluator + generic boundary-hook compatible integration prototype.
Separate task ID; not wired to factory registry/renderer/export, not live authority.
"""
import hashlib
import numpy as np
from bimanual_so101.factory.evaluators_cooperative_bimanual import CooperativeBimanualStackTaskEvaluator
from bimanual_so101.factory.tasks import cooperative_stack_bimanual as m
from bimanual_so101.factory.tasks.cooperative_stack_native import compute_phase2_tape_sha256
from .support_gate import GreenSupportGate,replan_measured_receiver,need,tilt
from .prototype_v3 import path,qd,cn,pace,arr
TASK_ID='cooperative_stack_bimanual_supported_v0';MAX_STEPS=2100
class SupportedEvaluator(CooperativeBimanualStackTaskEvaluator):
 def reset_state(self):
  super().reset_state();self.support=GreenSupportGate();self.support_replan_info=None;self.support_tape=None;self.support_rel=None;self.support_source=None;self._native_guard_frame=None;self.support_frames=[]
 def reset(self,*args,**kw):
  need(kw.get('green_spawn_side')=='left','distinct supported variant accepts left spawn only')
  super().reset(*args,**kw)
 def _check_common_guards(self,frame,**kw):
  self._native_guard_frame=None
  if kw['cograsp_mode']:
   self._fail('supported_variant_no_cograsp');return None
  if kw['stage']==2 and self.support_replan_info is None and np.max(frame.object_pad_forces['GreenCubeTop'][1])>=self.spec.contact_N:
   self._fail('supported_variant_premature_receiver_contact');return None
  r=super()._check_common_guards(frame,**kw)
  if r is not None:self._native_guard_frame=frame
  return r
 def update(self,frame):
  super().update(frame)
  if self.failure is not None:return
  # Only actual guarded frame callbacks after actual first phase dispatch. No synthetic clock/label.
  if self.phase2_replan_info is not None and self.support_replan_info is None:
   if self._native_guard_frame is not frame:
    self._fail('supported_variant_frame_not_native_guarded');return
   try:
    from .support_certificate import frame_record
    self.support_frames.append(frame_record(frame));self.support.update(frame,native_guard_ok=True)
   except ValueError as e:self._fail('support_telemetry:'+str(e))
  if self.flags['boundary2_mid_settled'] and self.support_replan_info is None:self._fail('supported_variant_missing_support_replan')
 @property
 def success(self):
  return super().success and self.support_replan_info is not None
 def summary(self):
  return {**super().summary(),'task_id':TASK_ID,'supported_transfer_replan':self.support_replan_info,'support_actual_latch':self.support_source is not None,'native_registry_qualified':False}
 def record_support(self,frame,boundary_tick,prior,seed):
  need(self.failure is None and self.phase2_replan_info is not None and self.support_replan_info is None,'invalid support lifecycle')
  latch=self.support.latched;need(latch is not None,'support not physically latched')
  need(type(boundary_tick) is int and boundary_tick>self.replan1_boundary_tick and prior==boundary_tick,'support boundary clock')
  need(self._native_guard_frame is not None and abs(frame.t_s-self._native_guard_frame.t_s)<=1/60+1e-6,'support boundary current guarded freshness')
  fh=self._check_common_guards(frame,stage=2,left_carrying=False,right_carrying=False,cograsp_mode=False,left_home_err_deg=float(np.degrees(np.max(abs(frame.q[0,:5]-self.home_q_2x5[0])))),right_home_err_deg=float(np.degrees(np.max(abs(frame.q[1,:5]-self.home_q_2x5[1])))))
  need(fh is not None and self.failure is None,'support boundary native guards')
  tape,events,a,rel=replan_measured_receiver(latch,frame,native_guard_ok=True,seed=seed)
  need(prior+len(tape)<=MAX_STEPS,'support suffix horizon')
  self.support_tape=tape.copy();self.support_rel=rel.copy();self.support_source=latch
  self.support_replan_info={'boundary_tick':boundary_tick,'t_s':float(frame.t_s),'pose_xyzw':list(latch.pose_xyzw),'current_green_state_xyzw':np.r_[frame.objects['GreenCubeTop'][:3],frame.objects['GreenCubeTop'][4:7],frame.objects['GreenCubeTop'][3],frame.objects['GreenCubeTop'][7:]].tolist(),'q_12':np.asarray(frame.q).reshape(12).tolist(),'actual_dwell_s':float(latch.dwell_s),'phase_motion_sha256':compute_phase2_tape_sha256(tape),'phase_ticks':len(tape),'audit':a,'used_measured_pose':True}
  return tape

def donor_prefix(mt,frame,source,seed,prior):
 """Build left red stack+green table placement, right safe preposition ONLY.
 No receiver prediction/labels in this returned segment; actual support boundary replans.
 """
 emb=m.canonical_so101_embodiment();info=mt.validate(emb);need(mt.replan_stage==1,'invalid measured tower stage')
 need(mt.green_spawn_side=='left','distinct left supported variant')
 op=m.GRIPPER_OPEN_RAD;cl=m.LEFT_GRASP_CLOSED_RAD;via=np.asarray(emb.unfold_via_rad[:5]);site=(-.02,-.155)
 l0=np.asarray(mt.staging_arm_q_6d);r0=np.asarray(mt.retreating_arm_q_6d)
 need(np.max(abs(frame.q[0]-l0))<=.005 and np.max(abs(frame.q[1]-r0))<=.005,'measured boundary q mismatch')
 base_xy=tuple(info['base_xy_usd']);base_z=float(info['base_z_m']);base=m._measured_base_transform_sg(info['base_pose_xyzw']);bv=m._cube_verts(base)
 g=np.asarray(frame.objects['GreenCubeTop']);need(abs(g[2]-.020)<=.001 and tilt(g[3:7])<=2 and np.max(frame.object_pad_forces['GreenCubeTop'])<.05,'green source must be upright table resting')
 from scipy.spatial.transform import Rotation
 gy=float(Rotation.from_quat(np.r_[g[4:7],g[3]]).as_euler('zyx',degrees=True)[0]);gxy=tuple(g[:2])
 need(np.linalg.norm(np.asarray(gxy)-np.asarray(source['green_source_xy_usd']))<=.005,'green source drift')
 with m.use_arm_layout(emb.arm_layout_preset):
  rp=m._solve_canonical_pickup_with_rel('left',tuple(source['red_source_xy_usd']),float(source['red_source_yaw_deg']),lift_z_m=.120,home_pose_preset=emb.home_pose_preset);rl=rp['rel_tcp_to_cube']
  mid,mid_t,_=m._solve_grasp_relative_drop('left',rl,base_xy,base_z+.04,q_seed_hint=l0[:5]);mid_pre=m._solve_elevated_above_drop('left',mid,rl,base_xy,base_z+.105)
  l1=path(qd(l0[:5],l0[5],2),cn(l0[:5],l0[5],mid_pre,cl,'left',True,seed+201),pace(mid_pre,mid,cl,cl),qd(mid,cl,6),pace(mid,mid,cl,op),qd(mid,op,12));red_release=len(l1)-1
  l2=path(pace(mid,mid_pre,op,op,.022),cn(mid_pre,op,via,op,'left',False,seed+202))
  pg=m._solve_canonical_pickup_with_rel('left',gxy,gy,lift_z_m=.120,home_pose_preset=emb.home_pose_preset)
  lp,pe=m._build_arm_pick_to_prestage('left',np.r_[via,op],pg,via,seed=seed+203,initial_dwell=2)
  drop,pt,_=m._solve_grasp_relative_drop('left',pg['rel_tcp_to_cube'],site,.020,q_seed_hint=pg['q_lift']);pp=m._solve_elevated_above_drop('left',drop,pg['rel_tcp_to_cube'],site,.085)
  xy=m.sg_xy_to_usd_xy(*pt[:2,3]);need(np.linalg.norm(np.asarray(xy)-base_xy)>=.075 and abs(pt[2,3]-.020)<=.003,'support geometry')
  part=path(cn(pg['q_lift'],cl,pp,cl,'left',True,seed+210),pace(pp,drop,cl,cl),qd(drop,cl,6),pace(drop,drop,cl,op),qd(drop,op,12))
  release=len(l1)+len(l2)+len(lp)+len(part)-1
  l3=path(pace(drop,pp,op,op,.022),cn(pp,op,via,op,'left',False,seed+211),qd(via,op,20));l=path(l1,l2,lp,part,l3)
  r=path(qd(r0[:5],r0[5],2),cn(r0[:5],r0[5],via,op,'right',False,seed+300),qd(via,op,20));rs=len(l)-40
  tape=m._merge_concurrent_arm_tapes(l,r,left_start_tick=0,right_start_tick=rs)
  lock=len(l1)+len(l2)+pe['grasp_locked'];pick=len(l1)+len(l2)+pe['pre_pick']
  ff=m.audit_pickup_approach_fixed_finger(tape[:,:5],'left',gxy,gy-90,pre_pick_tick=pick,grasp_locked_tick=lock)
  a=m._audit_bimanual_tape(tape,emb,left_carry_intervals=((0,red_release),(lock,release)),left_rels=(rl,pg['rel_tcp_to_cube']),static_obstacle_verts=(bv,))
  up=m._audit_bimanual_tape(tape,emb,left_carry_intervals=((lock,release),),left_rels=(pg['rel_tcp_to_cube'],),static_obstacle_verts=(m._cube_verts(mid_t),))
  need(a['raw_bounds'] and a['max_arm_rate']<=.035+1e-6 and a['max_jaw_rate']<=.040+1e-6 and a['min_gripper_table_mm']>=9.1 and a['min_camera_table_mm']>=15 and a['min_inter_arm_mm']>=14 and a['min_concurrent_inter_arm_mm']>=25 and a['concurrent_dual_arm_ticks']>=20 and a['min_payload_bottom_mm']>=-3 and a['max_payload_obstacle_overlap_z_mm']<=3 and up['max_payload_obstacle_overlap_z_mm']<=3 and ff['min_full_approach_margin_mm']>=1 and ff['min_camera_cube_clr_mm']>=12.5,'donor prefix original safety gates')
  need(prior+len(tape)<=MAX_STEPS,'donor prefix horizon')
  events={'green_grasp_locked':lock,'green_release':release,'donor_clear':len(l)-1,'right_safe_preposition_start':rs}
  rep={**a,'support_nominal_preview_xy':list(xy),'physical_support_required':True,'stack_xy_error_mm':float(np.linalg.norm(mid_t[:2,3]-base[:2,3])*1000),'stack_z_error_mm':float(abs(mid_t[2,3]-base_z-.04)*1000)}
  return m.ReplannedBimanualPhaseResult(1,tape,events,info,rep,compute_phase2_tape_sha256(tape),concurrent_dual_arm_ticks=a['concurrent_dual_arm_ticks'],min_concurrent_inter_arm_mm=a['min_concurrent_inter_arm_mm'],cross_side_handover_used=False)
class BoundaryHook:
 """Compatible existing native generic boundary_replan_hook call shape."""
 def __init__(self,source,seed):self.source=source;self.seed=int(seed)
 def has_pending(self,lane,ev):return ev.phase2_replan_info is None or ev.support_replan_info is None or ev.phase3_replan_info is None
 def replan(self,lane,ev,frame,tick,prior,max_steps):
  need(type(tick) is int and tick==prior and max_steps==MAX_STEPS and ev.failure is None,'boundary exact clock/guard/horizon')
  if ev.phase2_replan_info is None:
   mt=ev.revalidate_boundary1_at_replan(frame,boundary_tick=tick);res=donor_prefix(mt,frame,self.source,self.seed,prior);ev.record_mid_replan(res,boundary_tick=tick);tape=res.phase_tape_12d
  elif ev.support_replan_info is None:
   tape=ev.record_support(frame,tick,prior,self.seed+300)
  else:
   mt=ev.revalidate_boundary2_at_replan(frame,boundary_tick=tick)
   # measured support pose provenance and direct pitched grip, never old H1 side grip.
   sup=ev.support_source.pose_xyzw
   from scipy.spatial.transform import Rotation
   yaw=float(Rotation.from_quat(sup[3:]).as_euler('zyx',degrees=True)[0])
   res=m.replan_top_stack_from_measured_mid(measured_tower=mt,green_cube_xy_usd=sup[:2],green_cube_yaw_deg=yaw,green_spawn_side='right',right_rel_tcp_to_cube=ev.support_rel,seed=self.seed,prior_steps_executed=prior,max_total_steps=MAX_STEPS)
   ev.record_top_replan(res,boundary_tick=tick);tape=res.phase_tape_12d
  need(prior+len(tape)<=MAX_STEPS and tape.shape[1]==12 and np.isfinite(tape).all(),'boundary result bounds')
  return tape
 def as_native_hook(self):return {'has_pending':self.has_pending,'replan':self.replan}
