"""Cooperative sequential two-arm stack research generator: CPU nominal geometry only.
No native scene/Stage1/Stage2 support or physical success claim.
Adapted from the owner-local V4 prototype, source SHA 46cdfd33b9b50c7317a43270e9517b2a2f0f32fe2d7d9b65b02545b2c3027345.
"""
import hashlib, math
import numpy as np
from scipy.spatial.transform import Rotation
from bimanual_so101.factory.contracts import canonical_so101_embodiment, EmbodimentSpec, ExpertPlanArtifact, QualificationRecord, TaskSpec, SceneSpec, SceneObjectSpec, SkillStepSpec, SyncRuleSpec, PredicateSpec, compute_effective_scene_digest
from bimanual_so101.factory.tasks.cube_stack import solve_multi_pitch_ik,_pace_segment,_dwell,_append_chunk,audit_pickup_approach_fixed_finger
from bimanual_so101.core.geometry import CUBE_EDGE_M,CUBE_MASS_KG,TABLE_POS_M,TABLE_SIZE_M
from bimanual_so101.schedulegen.kinematics import forward_kinematics,gripper_table_clearance,camera_table_clearance,inter_arm_clearance,use_arm_layout
from bimanual_so101.schedulegen.motion_planner import plan_connecting_segment,_decimate_dense_path
from bimanual_so101.schedulegen.contracts import GRIPPER_OPEN_RAD,LEFT_GRASP_CLOSED_RAD,TABLETOP_CUBE_GRASP_CLOSED_RAD
from bimanual_so101.schedulegen.bridge import validate_raw_recovery_action_bounds
from bimanual_so101.schedulegen.cluttered_room_dr import usd_xy_to_sg_xy,sg_xy_to_usd_xy
CORNERS=np.array([[a,b,c] for a in(-.02,.02) for b in(-.02,.02) for c in(-.02,.02)])
def need(v,msg):
 if not v:raise ValueError(msg)
def cube_transform(xy,z,yaw):
 a=np.eye(4);a[:3,3]=[*usd_xy_to_sg_xy(*xy),z];a[:3,:3]=Rotation.from_euler('z',yaw-np.pi/2).as_matrix();return a
def verts(T):return CORNERS@T[:3,:3].T+T[:3,3]
def tilt(T):return float(np.degrees(np.arccos(np.clip(T[2,2],-1,1))))
def arm_plan(arm,source,target,source_yaw,target_z,emb,seed):
 # Fixed pitch for a consistent grasp transport orientation; independently measured FK, never assumed drop position.
 # Search same pitch for all waypoint IKs, no tuning per locked evaluation; first feasible CPU candidate.
 home=np.asarray((emb.q_home_left_rad if arm=='left' else emb.q_home_right_rad),float);via=np.asarray(emb.unfold_via_rad[:5],float);closed=TABLETOP_CUBE_GRASP_CLOSED_RAD
 start_cube=cube_transform(source,.02,source_yaw)
 # Exact canonical adaptive 90° cube symmetry pickup, translated for right arm only after same calibrated FK check.
 from bimanual_so101.schedulegen.skill_extractor import extract_skill_library,_adapt_left_pickup_symmetric
 from bimanual_so101.schedulegen.contracts import SceneConfig
 from bimanual_so101.schedulegen.kinematics import get_arm_base_xyz,solve_ik_5dof,camera_to_cube_clearance,fixed_finger_cube_top_margin_m
 delta=get_arm_base_xyz(arm)-get_arm_base_xyz('left');source_sg=np.array(usd_xy_to_sg_xy(*source));equiv=source_sg-delta[:2]
 tmpl=extract_skill_library()['left_pickup_cube'];pp,pick,_,lift=_adapt_left_pickup_symmetric(tmpl,SceneConfig(cube_xy=tuple(equiv),cube_yaw=source_yaw-np.pi/2,lift_target_z_m=.12),home_pose_preset=emb.home_pose_preset)
 for q in (pp,pick,lift):
  f=forward_kinematics(q,arm);f0=forward_kinematics(q,'left');need(np.max(abs(f.T_tcp[:3,3]-f0.T_tcp[:3,3]-delta))<1e-12 and np.array_equal(f.T_tcp[:3,:3],f0.T_tcp[:3,:3]),'arm translation calibration mismatch')
 f=forward_kinematics(pick,arm);margin=fixed_finger_cube_top_margin_m(f,source_sg,source_yaw-np.pi/2);need(margin>=.001,'canonical fixed-finger endpoint')
 need(gripper_table_clearance(f,closed)>=.0091 and camera_to_cube_clearance(f,start_cube)>=.014,'canonical adaptive pickup clearance')
 rel=np.linalg.inv(f.T_tcp)@start_cube
 target_sg=np.array(usd_xy_to_sg_xy(*target));seed_q,_,_,_=solve_multi_pitch_ik(arm,tuple(target),target_z+.006,mirror_right=arm=='right',pitches_deg=tuple(range(10,-41,-5)))
 candidates=[]
 for yaw in np.arange(-180,180,15):
  Tgoal=cube_transform(target,target_z,np.radians(yaw));want=Tgoal@np.linalg.inv(rel)
  for initial in (seed_q,np.r_[seed_q[0],pick[1:]]):
   drop=solve_ik_5dof(want,initial,arm=arm,min_tcp_z=.009,max_iters=100);fk=forward_kinematics(drop,arm);release=fk.T_tcp@rel
   xyerr=float(np.linalg.norm(release[:2,3]-target_sg));zerr=abs(release[2,3]-target_z)
   poserr=float(np.linalg.norm(fk.T_tcp[:3,3]-want[:3,3])); gt=min(gripper_table_clearance(fk,closed),gripper_table_clearance(fk,GRIPPER_OPEN_RAD));ct=camera_table_clearance(fk)
   if xyerr>.004 or zerr>.003 or tilt(release)>4 or poserr>.0025 or gt<.0091 or ct<.015:continue
   candidates.append((xyerr+zerr+tilt(release)*.0001,drop,release,xyerr,zerr,yaw,poserr))
 if not candidates:raise ValueError(f'{arm}: no calibrated grasp-relative drop with fixed guards')
 _,drop,release,xyerr,zerr,pitch,drop_err=min(candidates,key=lambda x:x[0]);ps,err_ps,_,_=solve_multi_pitch_ik(arm,tuple(target),.12,mirror_right=arm=='right',pitches_deg=tuple(range(10,-41,-5)));post=ps.copy();errs=[drop_err*1000,err_ps];need(max(errs)<=2.5,'raised transit IK')
 qb=[];gb=[];ev={}
 def add(q,g):_append_chunk(qb,gb,q,g)
 def count():return sum(map(len,qb))
 def event(n):ev[n]=count()-1
 def pace(a,b,ga,gg,rate=.018):add(*_pace_segment(np.vstack([a,b]),np.array([ga,gg]),arm_rate=rate,jaw_rate=.028))
 def connect(a,b,ga,gg,k,carry=False):
  q,g=plan_connecting_segment(a,ga,b,gg,arm,carrying_cube=carry,seed=seed+k);q,g=_decimate_dense_path(q,g);add(*_pace_segment(q,g,arm_rate=.028,jaw_rate=.032))
 add(*_dwell(home[:5],home[5],4));connect(home[:5],via,home[5],GRIPPER_OPEN_RAD,0);connect(via,pp,GRIPPER_OPEN_RAD,GRIPPER_OPEN_RAD,1);event('pre_pick')
 pace(pp,pick,GRIPPER_OPEN_RAD,GRIPPER_OPEN_RAD);add(*_dwell(pick,GRIPPER_OPEN_RAD,6));pace(pick,pick,GRIPPER_OPEN_RAD,closed);add(*_dwell(pick,closed,10));event('grasp_locked')
 pace(pick,lift,closed,closed);event('lifted');connect(lift,ps,closed,closed,2,True);event('pre_place');pace(ps,drop,closed,closed);add(*_dwell(drop,closed,6));event('placement_pose');pace(drop,drop,closed,GRIPPER_OPEN_RAD);add(*_dwell(drop,GRIPPER_OPEN_RAD,12));event('released');pace(drop,post,GRIPPER_OPEN_RAD,GRIPPER_OPEN_RAD);connect(post,via,GRIPPER_OPEN_RAD,GRIPPER_OPEN_RAD,3);connect(via,home[:5],GRIPPER_OPEN_RAD,home[5],4);add(*_dwell(home[:5],home[5],60));event('home_dwell')
 q=np.column_stack([np.concatenate(qb),np.concatenate(gb)]);need(np.array_equal(q[0],home) and np.allclose(q[-60:],home),'home endpoints')
 return q,ev,rel,release,dict(drop_requested_yaw_deg=float(pitch),canonical_pickup_fixed_finger_endpoint_mm=margin*1000,drop_and_transit_ik_max_mm=max(errs),release_xy_error_mm=float(xyerr*1000),release_z_error_mm=float(zerr*1000),release_tilt_deg=tilt(release),release_center_sg=release[:3,3].tolist())
def evaluate(seed,category,emb,overrides):
 rng=np.random.default_rng(seed);rnd=category=="randomized";j=.004 if rnd else 0; y=.002 if rnd else 0
 sourceR=np.array([.34,-.10])+rng.uniform(-j,j,2);sourceL=np.array([-.34,-.10])+rng.uniform(-j,j,2);target=np.array([-.04,-.23])+rng.uniform(-y,y,2);yawL,yawR=rng.uniform(-.035,.035,2) if rnd else (0.,0.)
 sourceR=np.array(overrides.get('right_cube_xy_usd',sourceR),float);sourceL=np.array(overrides.get('left_cube_xy_usd',sourceL),float);target=np.array(overrides.get('stack_target_xy_usd',target),float)
 yawL=math.radians(overrides['left_cube_yaw_deg']) if 'left_cube_yaw_deg' in overrides else yawL
 yawR=math.radians(overrides['right_cube_yaw_deg']) if 'right_cube_yaw_deg' in overrides else yawR
 with use_arm_layout(emb.arm_layout_preset):
  r,er,rr,pR,mR=arm_plan('right',sourceR,target,yawR,.020,emb,seed)
  # Base location in plan is computed from actual right-arm FK drop. Physical realization is unknown until live settled measurement.
  xyL=sg_xy_to_usd_xy(*pR[:2,3]);l,el,rl,pL,mL=arm_plan('left',sourceL,xyL,yawL,float(pR[2,3]+.04),emb,seed+100)
  hL=np.asarray(emb.q_home_left_rad);hR=np.asarray(emb.q_home_right_rad)
  tape=np.vstack([np.column_stack([np.tile(hL,(len(r),1)),r]),np.column_stack([l,np.tile(hR,(len(l),1))])]).astype(np.float32)
  ranges=validate_raw_recovery_action_bounds(tape);delta=np.abs(np.diff(tape,axis=0));arm=float(delta[:,[0,1,2,3,4,6,7,8,9,10]].max());jaw=float(delta[:,[5,11]].max());need(ranges['valid'] and arm<=.035+1e-6 and jaw<=.04+1e-6,'absolute commands/rate')
  fingerL=fingerR=1000.; grip=cam=inter=1000.; payload_bottom=1000.; payload_intrusion=0.;tilt_max=0.;payload_min_xy_other=1.;
  for k,q in enumerate(tape):
   fL=forward_kinematics(q[:5],'left');fR=forward_kinematics(q[6:11],'right');carR=er['grasp_locked']<=k<er['released'];carL=len(r)+el['grasp_locked']<=k<len(r)+el['released'];
   grip=min(grip,gripper_table_clearance(fL,float(q[5])),gripper_table_clearance(fR,float(q[11])));cam=min(cam,camera_table_clearance(fL),camera_table_clearance(fR));inter=min(inter,inter_arm_clearance(fL,fR,left_carrying=carL,right_carrying=carR,left_gripper_q=float(q[5]),right_gripper_q=float(q[11])))
   if er['pre_pick']<=k<=er['grasp_locked']:
    from bimanual_so101.schedulegen.kinematics import fixed_finger_cube_top_margin_m
    fingerR=min(fingerR,fixed_finger_cube_top_margin_m(fR,usd_xy_to_sg_xy(*sourceR),yawR-np.pi/2))
   if len(r)+el['pre_pick']<=k<=len(r)+el['grasp_locked']:
    from bimanual_so101.schedulegen.kinematics import fixed_finger_cube_top_margin_m
    fingerL=min(fingerL,fixed_finger_cube_top_margin_m(fL,usd_xy_to_sg_xy(*sourceL),yawL-np.pi/2))
   if carL or carR:
    T=(fL.T_tcp@rl if carL else fR.T_tcp@rr);V=verts(T);payload_bottom=min(payload_bottom,float(V[:,2].min()));tilt_max=max(tilt_max,tilt(T));other=verts(pR if carL else cube_transform(sourceL,.02,yawL));ilo=np.maximum(V.min(0),other.min(0));ihi=np.minimum(V.max(0),other.max(0));
    if np.all(ihi>ilo):payload_intrusion=max(payload_intrusion,float(ihi[2]-ilo[2]))
  ar=audit_pickup_approach_fixed_finger(r[:,:5],"right",tuple(sourceR),math.degrees(yawR-np.pi/2),pre_pick_tick=er["pre_pick"],grasp_locked_tick=er["grasp_locked"]);al=audit_pickup_approach_fixed_finger(l[:,:5],"left",tuple(sourceL),math.degrees(yawL-np.pi/2),pre_pick_tick=el["pre_pick"],grasp_locked_tick=el["grasp_locked"])
  align=float(np.linalg.norm(pL[:2,3]-pR[:2,3]));zerr=abs(float(pL[2,3]-pR[2,3]-.04));checks=dict(raw_bounds=ranges['valid'],rates=arm<=.035+1e-6 and jaw<=.04+1e-6,gripper_table=grip>=.0091,fixed_finger_approach=fingerL>=.001 and fingerR>=.001 and min(ar["min_full_approach_margin_mm"],al["min_full_approach_margin_mm"])>=1.0, camera_cube=min(ar["min_camera_cube_clr_mm"],al["min_camera_cube_clr_mm"])>=12.5,camera_table=cam>=.015,inter_arm=inter>=.014,payload_table=payload_bottom>=-.003,payload_other_cube_nominal_AABB=payload_intrusion<=.003,stack_alignment=align<=.012 and zerr<=.008,home_handoff=np.array_equal(tape[len(r)-1],tape[len(r)]),horizon=len(tape)<=1500)
  return dict(seed=seed,randomized=rnd,cpu_nominal_geometry_eligible=all(checks.values()),checks=checks,right=mR,left=mL,right_ticks=len(r),left_ticks=len(l),total_ticks=len(tape),control_hz=20,nominal_duration_s=len(tape)/20,min_fixed_finger_left_mm=fingerL*1000,min_fixed_finger_right_mm=fingerR*1000,min_gripper_table_mm=grip*1000,min_camera_table_mm=cam*1000,min_interarm_mm=inter*1000,max_arm_rate=arm,max_jaw_rate=jaw,min_payload_bottom_mm=payload_bottom*1000,max_nominal_payload_AABB_overlap_z_mm=payload_intrusion*1000,max_payload_tilt_deg=tilt_max,stack_xy_error_mm=align*1000,stack_z_error_mm=zerr*1000,source_pick_right=sourceR.tolist(),source_pick_left=sourceL.tolist(),source_yaw_right_deg=math.degrees(yawR),source_yaw_left_deg=math.degrees(yawL),requested_target=target.tolist(),right_pickup_full_audit=ar,left_pickup_full_audit=al,events_right=er,events_left={k:v+len(r) for k,v in el.items()},motion_sha256=hashlib.sha256(tape.tobytes()).hexdigest(),stage1_handoff_supported=False,physical_success=None),tape

TASK_ID = "cooperative_stack_cpu_v0"
GENERATOR_ID = "cooperative_sequential_ik_cpu_v0"
QUALIFICATION = QualificationRecord(status="unqualified", cpu_verified=False, gpu_physics_qualified=False, gpu_render_qualified=False, evidence_summary="Experimental CPU nominal geometry; independent measured base placement and native evaluator not implemented.", blockers=("No native scene/evaluator, no Stage1 bridge, no GPU or export.", "Must qualify single-arm stacking and measured base-release/settled-position replan before cooperative live motion."))
XY_LIMITS={"right_cube_xy_usd":((.34,-.10),.004),"left_cube_xy_usd":((-.34,-.10),.004),"stack_target_xy_usd":((-.04,-.23),.002)}
YAW_KEYS={"left_cube_yaw_deg","right_cube_yaw_deg"}
ALLOWED_COOPERATIVE_OVERRIDES: frozenset[str] = frozenset(XY_LIMITS) | frozenset(YAW_KEYS)
def validate_cooperative_overrides(raw):
    if raw is None:return {}
    need(isinstance(raw,dict),"cooperative overrides must be a mapping")
    need(not(set(raw)-set(XY_LIMITS)-YAW_KEYS),"Unknown cooperative override; only bounded source/target XY or yaw allowed")
    out={}
    for k,v in raw.items():
        if k in XY_LIMITS:
            center,tol=XY_LIMITS[k];need(isinstance(v,(list,tuple)) and len(v)==2 and all(type(x) in (float,int) and math.isfinite(x) for x in v),f"{k}: expected finite XY")
            need(all(abs(float(x)-c)<=tol+1e-10 for x,c in zip(v,center)),f"{k}: outside bounded CPU workspace")
            out[k]=[float(x) for x in v]
        else:
            need(type(v) in (int,float) and math.isfinite(v) and abs(v)<=2.0,f"{k}: yaw outside +/-2 deg")
            out[k]=float(v)
    return out

def build_cooperative_stack_task_spec():
    scene=SceneSpec(scene_id="so101_cooperative_stack_cpu_v0",frame_convention="usd_env_local_si_m_xyzw",objects=(
        SceneObjectSpec(name="Table",body_type="static_fixture",role="workspace_surface",nominal_pose_xyz_m=TABLE_POS_M,dimensions_m={"x":TABLE_SIZE_M[0],"y":TABLE_SIZE_M[1],"z":TABLE_SIZE_M[2]},color_rgb=(.35,.35,.35)),
        SceneObjectSpec(name="BlueBaseBlock",body_type="rigid",role="right_arm_moves_base",nominal_pose_xyz_m=(.34,-.10,.020),dimensions_m={"edge":CUBE_EDGE_M},mass_kg=.070,color_rgb=(.14,.36,.86)),
        SceneObjectSpec(name="RedCube",body_type="rigid",role="left_arm_moves_top",nominal_pose_xyz_m=(-.34,-.10,.020),dimensions_m={"edge":CUBE_EDGE_M},mass_kg=CUBE_MASS_KG,color_rgb=(.8,.1,.1)),
    ),required_physics_capabilities=("rigid_body",),randomization_axes={"source_xy":"+/-4 mm","stack_marker_xy":"+/-2 mm around (-.04,-.23)","cube_yaw":"+/-2 deg"},notes="CPU geometry only; target marker is declarative, neither physical fixture nor actual recorded pose. No distractors.")
    t=TaskSpec(task_id=TASK_ID,display_name="Cooperative Sequential Two-Cube Stack (CPU research HOLD)",language_intent="Right arm places the blue cube on the shared table marker and returns home. Left arm places the red cube on the blue cube and returns home.",arm_mode="bimanual_coupled",active_arms=("right","left"),default_generator_id=GENERATOR_ID,scene_spec=scene,skill_steps=(SkillStepSpec("right_pick_place_base",("right",),"Pick blue cube, place at marker, release, return home."),SkillStepSpec("left_pick_stack_red",("left",),"After right home, place red cube on predicted base, release, return home.")),sync_rules=(SyncRuleSpec("right_before_left","precedence","Right arm returns home before left starts; future physical measured settled base required."),),predicates=(PredicateSpec("nominal_stack_alignment","milestone","Predicted FK red/base XY<=12mm and relative Z40mm +/-8mm; NOT measured stack success."),PredicateSpec("cpu_geometry_only","safety_guard","Fixed-finger >=1mm; gripper-table >=9.1mm; camera-table>=15mm; interarm>=14mm; no physical validity claim.")),max_plan_steps=1500,qualification=QUALIFICATION,recommended_physics_backends=("ov_physx",),categories=("nominal","randomized"))
    t.validate();return t

class CooperativeStackCPUGenerator:
    generator_id=GENERATOR_ID;generator_family="scripted_ik_spline";supported_tasks=(TASK_ID,);qualification=QUALIFICATION
    def plan_episode(self,task,embodiment,seed,*,category="nominal",scene_overrides=None):
        need(task.task_id==TASK_ID and category in task.categories,"unsupported cooperative task/category")
        need(embodiment.spec_digest()==canonical_so101_embodiment().spec_digest(),"cooperative prototype requires exact canonical parallel folded-home embodiment")
        o=validate_cooperative_overrides(scene_overrides);r,tape=evaluate(int(seed),category,embodiment,o)
        need(bool(r['cpu_nominal_geometry_eligible']),f"cooperative nominal geometry failed: {r['checks']}")
        events={**{'right_'+k:v for k,v in r['events_right'].items()},**{'left_'+k:v for k,v in r['events_left'].items()}}
        def obj(xy,angle):
            h=math.radians(angle)/2;return [*xy,.020,0.,0.,math.sin(h),math.cos(h)]
        scene_params={'objects_init_xyzw':{'BlueBaseBlock':obj(r['source_pick_right'],r['source_yaw_right_deg']),'RedCube':obj(r['source_pick_left'],r['source_yaw_left_deg'])},'stack_target_xy_usd':r['requested_target'],'planned_base_release_center_sg':r['right']['release_center_sg'],'predicted_base_not_measured':True,'right_before_left':True,'physical_success':None,'no_render_or_dataset_export':True}
        emb=embodiment.spec_digest();tpl=task.scene_spec.spec_digest();digest=compute_effective_scene_digest(tpl,embodiment_digest=emb,seed=int(seed),category=category,scene_params=scene_params,applied_overrides=o)
        return ExpertPlanArtifact(task_id=TASK_ID,generator_id=GENERATOR_ID,category=category,seed=int(seed),scene_digest=digest,joint_targets_12d=tape,control_hz=20,phase_events=events,scene_params=scene_params,clearance_report=r,cpu_gates_passed=True,qualification_status="unqualified",embodiment_digest=emb,template_scene_digest=tpl,max_plan_steps=1500,eligible=True,stage1_handoff_supported=False,applied_overrides=o,warnings=("CPU nominal geometry research only. No native scene, measured base position, Stage1 handoff, physical certification, camera rendering or dataset export. This NPZ is a planned command tape, not a demonstration.",))
