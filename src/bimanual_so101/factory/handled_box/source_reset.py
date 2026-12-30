"""One authorized source-state0 initialization after OVPhysX warmup, before any commanded arm/physics step.
Direct native tensor readback, not the cache used to write the reset."""
import json,math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
def need(ok,msg):
 if not ok:raise RuntimeError(msg)
def safe(x):
 if isinstance(x,dict):return {k:safe(v) for k,v in x.items()}
 if isinstance(x,(tuple,list)):return [safe(v) for v in x]
 if isinstance(x,np.ndarray):return safe(x.tolist())
 if isinstance(x,(float,np.floating)) and not math.isfinite(float(x)):return repr(float(x))
 return x
def dump(path,d):
 with Path(path).open('x') as f:json.dump(safe(d),f,indent=2,allow_nan=False)
def direct_state(obj):
 from isaaclab_ov import tensor_types as TT
 a=np.asarray(obj.root_view.get_attribute(TT.RIGID_BODY_POSE).numpy(),dtype=np.float64).reshape(-1,7)
 b=np.asarray(obj.root_view.get_attribute(TT.RIGID_BODY_VELOCITY).numpy(),dtype=np.float64).reshape(-1,6)
 need(a.shape==(1,7) and b.shape==(1,6),'exact N1 native rigid binding shape')
 return np.r_[a[0],b[0]]
def compare(actual,reference):
 a=np.asarray(actual,dtype=np.float64);r=np.asarray(reference,dtype=np.float64)
 metrics={'actual_native_state_xyzw':a.tolist(),'expected_native_state_xyzw':r.tolist(),'position_error_m':None,'angle_error_deg':None,'linear_speed_m_s':None,'angular_speed_rad_s':None,'pass':False}
 if a.shape!=(13,) or r.shape!=(13,) or not np.isfinite(a).all() or not np.isfinite(r).all() or abs(np.linalg.norm(a[3:7])-1)>1e-4:return metrics
 pe=float(np.linalg.norm(a[:3]-r[:3]));ae=float(np.linalg.norm((Rotation.from_quat(r[3:7]).inv()*Rotation.from_quat(a[3:7])).as_rotvec())*180/np.pi);lin=float(np.linalg.norm(a[7:10]));ang=float(np.linalg.norm(a[10:13]))
 metrics.update(position_error_m=pe,angle_error_deg=ae,linear_speed_m_s=lin,angular_speed_rad_s=ang,**{'pass':bool(pe<=.0001 and ae<=.15 and lin<=1e-5 and ang<=1e-5)})
 return metrics
def initialize_source_state0(*,sim,scene,objs,source_state0,origins,out):
 import torch
 need(sim.get_physics_step_count()==0,'source reset after counted physics started')
 need(set(objs)==set(source_state0) and len(objs)==21,'complete 21 dynamic source bodies')
 ids=torch.tensor([0],dtype=torch.int64,device=scene.device);origin=np.asarray(origins,dtype=np.float64).reshape(1,3)[0]
 expected={}
 for n,v in source_state0.items():
  v=np.asarray(v,dtype=np.float64);need(v.shape==(13,) and np.isfinite(v).all() and np.max(np.abs(v[7:]))==0.,'source reset invalid '+n)
  expected[n]=np.r_[v[:3]+origin,v[[4,5,6,3]],np.zeros(6)]
 pre={n:compare(direct_state(obj),expected[n]) for n,obj in objs.items()}
 dump(Path(out)/'source_reset_prewrite.json',{'status':'AFTER_WARMUP_BEFORE_ANY_COMMANDED_PHYSICS_OR_ARM_WRITE','counted_physics_steps':sim.get_physics_step_count(),'objects':pre,'no_state_write_yet':True})
 try:
  for n,obj in objs.items():
   need(sim.get_physics_step_count()==0,'source reset midstep')
   pose=torch.as_tensor(expected[n][None,:7],dtype=torch.float32,device=scene.device);vel=torch.zeros((1,6),dtype=torch.float32,device=scene.device)
   # Public current IsaacLab 3.1 APIs; actor/XYZW pose, COM world velocities.
   obj.write_root_link_pose_to_sim_index(root_pose=pose,env_ids=ids)
   obj.write_root_com_velocity_to_sim_index(root_velocity=vel,env_ids=ids)
  scene.write_data_to_sim();sim.forward()  # updates kinematics without physics stepping
  need(sim.get_physics_step_count()==0,'source reset forward stepped physics')
  post={n:compare(direct_state(obj),expected[n]) for n,obj in objs.items()}
 except BaseException as e:
  dump(Path(out)/'source_reset_postwrite.json',{'status':'HOLD_RESET_WRITE_ERROR','error':repr(e),'counted_physics_steps':sim.get_physics_step_count(),'no_retry':True});raise
 passed=all(x['pass'] for x in post.values())
 dump(Path(out)/'source_reset_postwrite.json',{'status':'PASS_EXACT_DIRECT_NATIVE_RESET' if passed else 'HOLD_EXACT_DIRECT_NATIVE_RESET','counted_physics_steps':sim.get_physics_step_count(),'objects':post,'source_object_count':21,'single_initialization_pass':True,'no_poststart_state_writes':True,'no_retry':True})
 need(passed,'actual source state0 mismatch after official reset; see source_reset_postwrite.json')
 return post
