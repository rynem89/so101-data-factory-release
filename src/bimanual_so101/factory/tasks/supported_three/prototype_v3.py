"""Distinct supported-transfer three-cube tower CPU planning prototype only.
Never exports a native task bundle; predicted support pose is not measured physics.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
from bimanual_so101.factory.tasks import cooperative_stack_bimanual as m

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def need(x,msg):
 if not x:raise ValueError(msg)
def arr(q,g):return np.column_stack([q,g])
def path(*seq):return np.ascontiguousarray(np.vstack(seq),dtype=np.float64)
def qd(q,g,n):return arr(*m._dwell(q,g,n))
def cn(a,ga,b,gb,arm,carrying,seed):return arr(*m._connect_arm(a,ga,b,gb,arm,carrying=carrying,seed=seed))
def pace(a,b,ga,gb,rate=.018):return arr(*m._pace_segment(np.vstack([a,b]),np.array([ga,gb]),arm_rate=rate,jaw_rate=.028))
def rng_layout(seed,side):
 r=np.random.default_rng(seed); b=np.asarray(m.COOP_BIMANUAL_NOMINAL_BLUE_XY_USD)+r.uniform(-.005,.005,2);red=np.asarray(m.COOP_BIMANUAL_NOMINAL_RED_XY_USD)+r.uniform(-.005,.005,2);g=np.asarray(m.COOP_BIMANUAL_NOMINAL_GREEN_LEFT_XY_USD if side=='left' else m.COOP_BIMANUAL_NOMINAL_GREEN_RIGHT_XY_USD)+r.uniform(-.005,.005,2);target=np.asarray(m.COOP_BIMANUAL_NOMINAL_TARGET_XY_USD)+r.uniform(-.003,.003,2);by,ry,gy=r.uniform(-3,3,3);return b,red,g,target,by,ry,gy
SUPPORTED_VARIANT_MAX_STEPS=2100  # explicitly separate task horizon (105s control time)
def preview(seed):
 emb=m.canonical_so101_embodiment(); b,red,g,target,by,ry,gy=rng_layout(seed,'left')
 op=m.GRIPPER_OPEN_RAD;cl=m.LEFT_GRASP_CLOSED_RAD;via=np.asarray(emb.unfold_via_rad[:5]);site=(-.02,-.155)
 with m.use_arm_layout(emb.arm_layout_preset):
  s1=m._plan_stage1_concurrent(blue_xy_usd=b,blue_yaw_deg=by,red_xy_usd=red,red_yaw_deg=ry,target_xy_usd=target,emb=emb,seed=seed)
  br=s1['blue_release_sg'];bxy=m.sg_xy_to_usd_xy(*br[:2,3]);base=m._cube_transform_sg(bxy,.020,0.);bv=m._cube_verts(base)
  # Stage 2a: left finishes red stack; exact same native geometry, before transfer.
  l0=s1['left_prestage_q_6d'];r0=s1['right_end_q_6d'];rl=s1['left_rel_tcp_to_cube']
  mid,mid_t,_=m._solve_grasp_relative_drop('left',rl,bxy,.060,q_seed_hint=l0[:5]);mid_pre=m._solve_elevated_above_drop('left',mid,rl,bxy,.125)
  left1=path(qd(l0[:5],l0[5],2),cn(l0[:5],l0[5],mid_pre,cl,'left',True,seed+201),pace(mid_pre,mid,cl,cl),qd(mid,cl,6),pace(mid,mid,cl,op),qd(mid,op,12));red_released=len(left1)-1
  left2=path(pace(mid,mid_pre,op,op,.022),cn(mid_pre,op,via,op,'left',False,seed+202))
  # Stage 2b: left picks green in original left-side spawn, places at support location.
  pg=m._solve_canonical_pickup_with_rel('left',tuple(g),gy,lift_z_m=.120,home_pose_preset=emb.home_pose_preset)
  pick=m._build_arm_pick_to_prestage('left',np.r_[via,op],pg,via,seed=seed+203,initial_dwell=2)
  l_pick,pe=pick
  place,pt,_=m._solve_grasp_relative_drop('left',pg['rel_tcp_to_cube'],site,.020,q_seed_hint=pg['q_lift'])
  place_pre=m._solve_elevated_above_drop('left',place,pg['rel_tcp_to_cube'],site,.085)
  # predicted pose only; future live branch requires real measured settled green pose
  xy=m.sg_xy_to_usd_xy(*pt[:2,3]);yaw=float(np.degrees(np.arctan2(pt[1,0],pt[0,0]))+90)
  need(np.linalg.norm(np.asarray(xy)-bxy)>=.075,'support too close to tower')
  need(abs(pt[2,3]-.020)<=.003,'support placement height')
  pre=path(cn(pg['q_lift'],cl,place_pre,cl,'left',True,seed+210),pace(place_pre,place,cl,cl),qd(place,cl,6),pace(place,place,cl,op),qd(place,op,12))
  release=len(left1)+len(left2)+len(l_pick)+len(pre)-1
  left3=path(pace(place,place_pre,op,op,.022),cn(place_pre,op,via,op,'left',False,seed+211),qd(via,op,20))
  l=path(left1,left2,l_pick,pre,left3);glock=len(left1)+len(left2)+pe['grasp_locked'];gpick=len(left1)+len(left2)+pe['pre_pick']
  # Receiver remains away until the planned support dwell and donor clear. Actual future live validator must require measured support.
  gr=m._solve_pitched_top_pickup('right',tuple(xy),yaw,lift_z_m=.145)
  r,rpe=m._build_arm_pick_to_prestage('right',r0,gr,via,seed=seed+300,initial_dwell=2)
  rs=len(l)-40;need(rs+rpe['pre_pick']>=len(l),'receiver pre-pick precedes donor-clear boundary');s2=m._merge_concurrent_arm_tapes(l,r,left_start_tick=0,right_start_tick=rs)
  ff_l=m.audit_pickup_approach_fixed_finger(s2[:,:5],'left',tuple(g),gy-90,pre_pick_tick=gpick,grasp_locked_tick=glock)
  ff_r=m.audit_pickup_approach_fixed_finger(s2[:,6:11],'right',tuple(xy),yaw-90,pre_pick_tick=rs+rpe['pre_pick'],grasp_locked_tick=rs+rpe['grasp_locked'])
  audit=m._audit_bimanual_tape(s2,emb,left_carry_intervals=((0,red_released),(glock,release)),right_carry_intervals=((rs+rpe['grasp_locked'],len(s2)),),left_rels=(rl,pg['rel_tcp_to_cube']),right_rels=(gr['rel_tcp_to_cube'],),static_obstacle_verts=(bv,))
  # Independently check green payload against the existing upper red cube after red release.
  mv=m._cube_verts(mid_t);upper=m._audit_bimanual_tape(s2,emb,left_carry_intervals=((glock,release),),right_carry_intervals=((rs+rpe['grasp_locked'],len(s2)),),left_rels=(pg['rel_tcp_to_cube'],),right_rels=(gr['rel_tcp_to_cube'],),static_obstacle_verts=(mv,))
  checks=dict(raw_bounds=audit['raw_bounds'],rates=audit['max_arm_rate']<=.035+1e-6 and audit['max_jaw_rate']<=.040+1e-6,gripper_table=audit['min_gripper_table_mm']>=9.1,camera_table=audit['min_camera_table_mm']>=15.,inter_arm=audit['min_inter_arm_mm']>=14.,concurrent_inter_arm=audit['min_concurrent_inter_arm_mm']>=25.,concurrent_motion=audit['concurrent_dual_arm_ticks']>=20,fixed_fingers=all(x['min_full_approach_margin_mm']>=1. and x['min_camera_cube_clr_mm']>=12.5 for x in (ff_l,ff_r)),payload_table=audit['min_payload_bottom_mm']>=-3.,payload_base=audit['max_payload_obstacle_overlap_z_mm']<=3.,payload_mid=upper['max_payload_obstacle_overlap_z_mm']<=3.)
  # Do not fabricate a measured-state receipt: use explicit native preview-only construction, as original generator does.
  # Stage 3 direct right top placement uses predicted mid support and predicted staged green grasp transform.
  mxy=m.sg_xy_to_usd_xy(*mid_t[:2,3])
  result=dict(seed=seed,variant='three_cube_table_supported_transfer_cpu_prototype',checks=checks,stage1_ticks=len(s1['tape_12d']),stage2_ticks=len(s2),support_xy=xy,support_yaw_deg=yaw,support_z_m=float(pt[2,3]),support_to_tower_m=float(np.linalg.norm(np.asarray(xy)-bxy)),mid_release_xy=mxy,stage2_audit=audit,original_task_max_steps=m.COOP_BIMANUAL_MAX_PLAN_STEPS,supported_variant_max_steps=SUPPORTED_VARIANT_MAX_STEPS,receiver_overlap_ticks=40,receiver_pre_pick_tick=rs+rpe['pre_pick'],donor_clear_tick=len(l)-1,upper_payload_overlap_mm=upper['max_payload_obstacle_overlap_z_mm'],left_pickup_ff=ff_l['min_full_approach_margin_mm'],right_pickup_ff=ff_r['min_full_approach_margin_mm'],right_pickup_camera_mm=ff_r['min_camera_cube_clr_mm'],physical_success=None,stage1_handoff_supported=False,live_support_measurement_required=True)
  if not all(checks.values()):return result
  # Use old task's preview-state dataclass strictly INTERNAL; no receipt/export claims.
  st=m.MeasuredTowerSettleState(source='measured_physics_state',replan_stage=2,t_s=(len(s1['tape_12d'])+len(s2))/20.,base_pose_xyzw=tuple(m._obj_pose_xyzw(bxy,.020,0.)),base_lin_vel_mps=(0.,0.,0.),base_ang_vel_rad_s=(0.,0.,0.),base_table_force_n=1.18,mid_pose_xyzw=tuple(m._obj_pose_xyzw(mxy,.060,0.)),mid_lin_vel_mps=(0.,0.,0.),mid_ang_vel_rad_s=(0.,0.,0.),mid_base_force_n=.49,mid_table_force_n=0.,max_settled_pad_force_n=0.,settle_dwell_s=.6,min_concurrent_inter_arm_clearance_m=audit['min_concurrent_inter_arm_mm']/1000.,staging_arm='right',staging_arm_q_6d=tuple(s2[-1,6:]),staging_arm_hold_force_n=.35,staging_cube_z_m=.145,retreating_arm_q_6d=tuple(s2[-1,:6]),requested_target_xy_usd=tuple(target),green_spawn_side='right')
  s3=m.replan_top_stack_from_measured_mid(measured_tower=st,green_cube_xy_usd=xy,green_cube_yaw_deg=yaw,green_spawn_side='right',right_rel_tcp_to_cube=gr['rel_tcp_to_cube'],embodiment=emb,seed=seed,prior_steps_executed=len(s1['tape_12d'])+len(s2),max_total_steps=SUPPORTED_VARIANT_MAX_STEPS)
  full=path(s1['tape_12d'],s2,s3.phase_tape_12d);delta=np.abs(np.diff(full,axis=0));need(delta[:,[0,1,2,3,4,6,7,8,9,10]].max()<=.035+1e-6 and delta[:,[5,11]].max()<=.040+1e-6,'cross-phase rates')
  result.update(stage3_ticks=len(s3.phase_tape_12d),total_ticks=len(full),stage3_clearance=s3.clearance_report['min_inter_arm_mm'],stage3_concurrent=s3.min_concurrent_inter_arm_mm,whole_tape_sha256=hashlib.sha256(full.tobytes()).hexdigest(),cpu_geometry_pass=True)
  return result
def nonregression(reference_npz,expected_sha256):
 a=m.CooperativeBimanualStackGenerator().plan_episode(m.build_cooperative_stack_bimanual_task_spec(),m.canonical_so101_embodiment(),991050,category='randomized')
 p=Path(reference_npz);need(p.is_file() and sha(p)==expected_sha256,'explicit reviewed right-side reference NPZ SHA')
 with np.load(p) as z:old=z['joint_targets_12d']
 x=np.asarray(a.joint_targets_12d);need(np.array_equal(x,old),'right-side frozen tape changed')
 return dict(seed=991050,exact_array_equal=True,ticks=len(x),archive_sha=sha(p))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('seeds',nargs='*',type=int);p.add_argument('--right-nonregression',action='store_true');p.add_argument('--right-reference-npz',type=Path);p.add_argument('--right-reference-sha256');a=p.parse_args()
 if a.right_nonregression:
  try:print(json.dumps(nonregression(a.right_reference_npz,a.right_reference_sha256),default=str),flush=True)
  except Exception as e:print(json.dumps(dict(right_error=str(e))),flush=True)
 for seed in a.seeds:
  try:print(json.dumps(preview(seed),default=lambda o:o.tolist() if hasattr(o,'tolist') else str(o)),flush=True)
  except Exception as e:print(json.dumps(dict(seed=seed,error=str(e),cpu_geometry_pass=False,physical_success=None)),flush=True)
