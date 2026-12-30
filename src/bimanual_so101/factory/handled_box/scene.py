"""Exact native scene builder for the local approved handled-box source bundle."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from .bundle import DYN,STATIC,BODIES,need,sha
START=np.array([0.,-.15,0.]); ROT=Rotation.identity()
def build(bundle,robot_asset_root,enable_cameras=True):
 import isaaclab.sim as sim
 from isaaclab.scene import InteractiveSceneCfg
 from isaaclab.assets import RigidObjectCfg
 from isaaclab.utils import configclass
 from isaaclab.sim.schemas import MassCfg,UsdPhysicsCollisionCfg,UsdPhysicsRigidBodyCfg
 from isaaclab_isaacsim.sim.schemas import PhysxRigidBodyCfg,PhysxCollisionCfg
 from bimanual_so101.sim.task_scene_builders import (_build_task_arm_cfg,_make_kinematic_cuboid_cfg,_attach_lighting_and_layout,_apply_camera_cfgs,build_task_contact_bindings,_attach_contact_sensors)
 from bimanual_so101.sim.presets import build_physics_cfg
 from bimanual_so101.core.task_contract import ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,M16_IMAGE_HW,MOTOR_EQUIVALENCE_PROFILES,build_contract_for_profile
 from bimanual_so101.core.dual_assets import build_asset_contract,make_calibrated_model
 from typing import Any
 state0=bundle.state0()
 base=Path(robot_asset_root).resolve();robot=base/'source_physx_native_hulls_GEOMETRY_ONLY.usd';need(sha(robot)=='0750e2d969d0515be9c4770a74b46ff95a10805572649f70eb4118cc8de101b9','exact stock native hull USD mismatch');proof=build_asset_contract(robot,base/'camera_equipped/robotstudio_camera.usda',base/'camera_equipped/portable_manifest.json','046c19d7bc02dd9cd42b9e7db681fbdfbe3a9a225906f8e2e817195e39176d69');model,cal=make_calibrated_model(proof,robot);need(cal['exact_joint_parity'],'stock asset parity')
 env=ENV_PROFILE_HYBRID_LEGACY_OVERHEAD;contract=build_contract_for_profile(env);layout='tabletop_parallel_v1';profile=MOTOR_EQUIVALENCE_PROFILES['ov_physx_fallback'];profile.validate_allowed()
 f={'__annotations__':{},'left_arm':_build_task_arm_cfg('left',motor_profile_name='ov_physx_fallback',arm_layout_preset=layout,home_pose_preset='folded_home_v1',robot_usd_path=robot),'right_arm':_build_task_arm_cfg('right',motor_profile_name='ov_physx_fallback',arm_layout_preset=layout,home_pose_preset='folded_home_v1',robot_usd_path=robot),'table':_make_kinematic_cuboid_cfg('{ENV_REGEX_NS}/Table',(1.2,.8,.05),(0,0,-.025),(.55,.46,.36),static_friction=.9,dynamic_friction=.8)}
 for side,x in [('left',-.18),('right',.18)]:
  f[side+'_arm'].init_state.pos=(x,-.28,.12)
  name='PedestalL' if side=='left' else 'PedestalR';f[name.lower()]=_make_kinematic_cuboid_cfg('{ENV_REGEX_NS}/'+name,(.10,.07,.15008145),(x-.0208,-.28,.075040725),(.25,.25,.25))
 def rigid(name,asset,p):
  if name in state0:p=state0[name][:3];quat=state0[name][[4,5,6,3]]
  else:quat=(0.,0.,0.,1.)
  f[name.lower()]=RigidObjectCfg(prim_path='{ENV_REGEX_NS}/'+name,spawn=sim.UsdFileCfg(usd_path=str(bundle.file(f'{asset}.usda')),activate_contact_sensors=True),init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(p),rot=tuple(quat),lin_vel=(0.,0.,0.),ang_vel=(0.,0.,0.)))
 rigid('Box','Box',START);rigid('Shelf','Shelf',(0.,0.,0.))
 for i in range(20):rigid('Nut'+str(i),'Nut',state0['Nut'+str(i)][:3])
 _attach_lighting_and_layout(f,environment_profile=env,arm_layout_preset=layout)
 _apply_camera_cfgs(f,contract=contract,renderer_variant='ovrtx_pathtraced',resolution_hw=M16_IMAGE_HW,ov_preset_spec=None,clean_poses={},enable_cameras=enable_cameras,enable_shadows=True,async_rendering=False)
 bindings=build_task_contact_bindings(DYN,STATIC);_attach_contact_sensors(f,bindings)
 f['__annotations__']={k:(type(v) if v is not None else Any) for k,v in f.items() if k!='__annotations__'}
 cls=configclass(type('AirseaiSharedBoxSceneCfg',(InteractiveSceneCfg,),f));return SimpleNamespace(sim=sim.SimulationCfg(dt=1/120,render_interval=6 if enable_cameras else 1,physics=build_physics_cfg('ov_physx')),scene=cls(num_envs=1,env_spacing=4.),contract=contract,motor_profile=profile,model=model,contact_bindings=bindings,dynamic_prims=DYN,static_prims=STATIC,object_attr_map={n:n.lower() for n in DYN},canonical_qualified=False,physics_hz=120,control_hz=20,decimation=6,task_id='handled_loaded_box_source_v1')
