"""Distinct Stage1-only supported-transfer task registration."""
from dataclasses import replace
import hashlib
import numpy as np
from bimanual_so101.factory.tasks import cooperative_stack_bimanual as m
from bimanual_so101.factory.contracts import ExpertPlanArtifact,SkillStepSpec,SyncRuleSpec,PredicateSpec,compute_effective_scene_digest
from .prototype_v3 import rng_layout
TASK_ID='cooperative_stack_bimanual_supported_v0'
GENERATOR_ID='cooperative_supported_three_replan_v0'
PROMPT='Stack the blue, red and green cubes in that order. Right arm places the blue base; left arm places the red middle, then transfers green to the shared staging region. Right arm picks up green from the table and places it on red. Both arms return home.'
def overrides(x):
 x=dict(x or {})
 if set(x)-{'green_spawn_side'} or x.get('green_spawn_side','left')!='left':raise ValueError('supported variant only exact left spawn, no other overrides')
 return {'green_spawn_side':'left'}
def task_spec():
 x=m.build_cooperative_stack_bimanual_task_spec()
 objs=tuple(replace(o,nominal_pose_xyz_m=(*m.COOP_BIMANUAL_NOMINAL_GREEN_LEFT_XY_USD,.020)) if o.name=='GreenCubeTop' else o for o in x.scene_spec.objects)
 scene=replace(x.scene_spec,scene_id='so101_cooperative_stack_bimanual_supported_v0',objects=objs,randomization_axes={'source_xy':'+/-5mm','stack_target_xy':'+/-3mm','cube_yaw':'+/-3deg','green_spawn_side':'left only'},notes='Distinct table supported transfer, Stage1 experimental; no export.')
 return replace(x,task_id=TASK_ID,display_name='Cooperative 3-cube stack with supported cross-side transfer (Stage1 experimental)',language_intent=PROMPT,default_generator_id=GENERATOR_ID,scene_spec=scene,skill_steps=(x.skill_steps[0],x.skill_steps[1],SkillStepSpec('left_mid_stack_and_green_supported_transfer',('left','right'),'Left places middle, lifts green and releases onto measured table support; right prepositions without contact.'),SkillStepSpec('measured_support_receiver_replan',('right','left'),'Verify released stable support then replan right pick from current measured pose.'),x.skill_steps[3],x.skill_steps[4]),sync_rules=(SyncRuleSpec('supported_three_boundary','precedence','Three measured replans; common physical guards; no cograsp.'),),predicates=(*x.predicates,PredicateSpec('green_supported_transfer','milestone','Left bilateral lift, measured table release support dwell, right measured receiver replan and grasp; no cograsp.')),max_plan_steps=2100,categories=('randomized',))
class Generator:
 generator_id=GENERATOR_ID;generator_family='scripted_ik_spline';supported_tasks=(TASK_ID,);qualification=m.COOP_BIMANUAL_QUALIFICATION
 def plan_episode(self,task,embodiment,seed,*,category='randomized',scene_overrides=None):
  if task.task_id!=TASK_ID or category!='randomized' or embodiment.spec_digest()!=m.canonical_so101_embodiment().spec_digest():raise ValueError('exact supported randomized canonical task only')
  ov=overrides(scene_overrides);b,r,g,t,by,ry,gy=rng_layout(seed,'left')
  with m.use_arm_layout(embodiment.arm_layout_preset):s=m._plan_stage1_concurrent(blue_xy_usd=b,blue_yaw_deg=by,red_xy_usd=r,red_yaw_deg=ry,target_xy_usd=t,emb=embodiment,seed=seed)
  a=s['tape_12d'].astype(np.float32);n=len(a)
  sp={'objects_init_xyzw':{'BlueBaseBlock':m._obj_pose_xyzw(b,.020,by),'RedCubeMid':m._obj_pose_xyzw(r,.020,ry),'GreenCubeTop':m._obj_pose_xyzw(g,.020,gy)},'stack_target_xy_usd':t.tolist(),'blue_source_xy_usd':b.tolist(),'blue_source_yaw_deg':float(by),'red_source_xy_usd':r.tolist(),'red_source_yaw_deg':float(ry),'green_source_xy_usd':g.tolist(),'green_source_yaw_deg':float(gy),'green_spawn_side':'left','stage1_ticks':n,'requires_three_measured_replans':True,'stage1_initial_tape_only':True,'prompt':PROMPT,'support_target_xy_usd':[-.02,-.155]}
  ed=embodiment.spec_digest();td=task.scene_spec.spec_digest();sd=compute_effective_scene_digest(td,embodiment_digest=ed,seed=seed,category=category,scene_params=sp,applied_overrides=ov)
  return ExpertPlanArtifact(task_id=TASK_ID,generator_id=GENERATOR_ID,category=category,seed=seed,scene_digest=sd,joint_targets_12d=a,control_hz=20,phase_events={**{k:int(v) for k,v in s['events'].items()},'replan1_boundary_tick':n-1},scene_params=sp,clearance_report={**s['audit'],'stage1_checks':s['checks'],'motion_sha256':hashlib.sha256(a.tobytes()).hexdigest()},cpu_gates_passed=True,qualification_status='unqualified',embodiment_digest=ed,template_scene_digest=td,max_plan_steps=2100,eligible=True,stage1_handoff_supported=True,applied_overrides=ov,warnings=('Initial tape only; three measured online replans mandatory. Stage1 experimental, Stage2 prohibited.',))
