"""CPU-only proposed support-phase validator and measured receiver replan.
Not registered with native evaluator/factory. Native common guard and live 60Hz
callback must surround every update; synthetic tests do not qualify motion.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from bimanual_so101.factory.tasks import cooperative_stack_bimanual as m
from bimanual_so101.factory.task_evaluators import MultiObjectFrame

def need(x,msg):
 if not x:raise ValueError(msg)
def pair(frame,a,b):
 keys=[k for k in ((a,b),(b,a)) if k in frame.pair_forces]
 need(len(keys)==1,'missing or duplicate explicit contact telemetry: '+a+':'+b)
 return float(frame.pair_forces[keys[0]])
def tilt(wxyz):return float(np.degrees(np.arccos(np.clip(Rotation.from_quat(np.r_[wxyz[1:],wxyz[0]]).as_matrix()[2,2],-1,1))))
def stable(s):return np.linalg.norm(s[7:10])<.015 and np.linalg.norm(s[10:13])<.15

@dataclass(frozen=True)
class SupportLatch:
 tick_s:float
 pose_xyzw:tuple
 donor_q:tuple
 receiver_q:tuple
 dwell_s:float
 target_xy:tuple

class GreenSupportGate:
 """Distinct task gate: actual donor lift -> released support -> donor clear."""
 def __init__(self,target=(-.02,-.155)):
  self.target=np.asarray(target,dtype=float);need(self.target.shape==(2,) and np.isfinite(self.target).all(),'support target')
  self.last=None;self.lift=0.;self.rest=0.;self.anchor=None;self.donor_lifted=False;self.latched=None
 def update(self,frame:MultiObjectFrame,*,native_guard_ok:bool):
  # This is additional to native guard, never replaces torque/contact checks.
  need(native_guard_ok is True,'native guard failure');self.latched=None  # refresh only from contiguous currently-valid frames; history retained in rest/anchor
  frame.validate(('BlueBaseBlock','RedCubeMid','GreenCubeTop'),require_measured_kinematics=True)
  if self.last is not None:need(abs(frame.t_s-self.last-1/60)<1e-6,'noncontiguous physical 60Hz frames')
  self.last=float(frame.t_s);g=np.asarray(frame.objects['GreenCubeTop']);pads=np.asarray(frame.object_pad_forces['GreenCubeTop'])
  table=pair(frame,'GreenCubeTop','Table');ob=pair(frame,'GreenCubeTop','BlueBaseBlock');om=pair(frame,'GreenCubeTop','RedCubeMid')
  donor=float(np.min(pads[0]))>=.05 and float(np.max(pads[1]))<.05 and g[2]>=.06 and table<.05 and ob<.05 and om<.05
  self.lift=self.lift+1/60 if donor else 0.
  self.donor_lifted|=self.lift+1e-9>=.5
  # Never latch without full donor lift, correct measured tower, table support and release.
  b=np.asarray(frame.objects['BlueBaseBlock']);r=np.asarray(frame.objects['RedCubeMid'])
  tower=(stable(b) and stable(r) and np.linalg.norm(r[:2]-b[:2])<=.018 and .036<=r[2]-b[2]<=.045 and tilt(b[3:7])<=15 and tilt(r[3:7])<=15 and .30<=pair(frame,'RedCubeMid','BlueBaseBlock')<=.75 and .80<=pair(frame,'BlueBaseBlock','Table')<=1.60 and pair(frame,'RedCubeMid','Table')<.05 and np.max(frame.object_pad_forces['BlueBaseBlock'])<.05 and np.max(frame.object_pad_forces['RedCubeMid'])<.05)
  # Donor at planned clear standby measured q, not hidden clock or command.
  emb=m.canonical_so101_embodiment();via=np.asarray(emb.unfold_via_rad[:5]);clear=np.max(abs(np.asarray(frame.q[0,:5])-via))<=np.radians(3.)
  cond=self.donor_lifted and tower and clear and 0.017<=g[2]<=.023 and np.linalg.norm(g[:2]-self.target)<=.008 and np.linalg.norm(g[:2]-b[:2])>=.075 and tilt(g[3:7])<=15 and stable(g) and .35<=table<=.75 and ob<.05 and om<.05 and np.max(pads)<.05
  if not cond:self.rest=0.;self.anchor=None;return None
  if self.anchor is None:self.anchor=g[:7].copy()
  else:
   # Require contiguous stationary pose, not sparse accumulated dwell.
   if np.linalg.norm(g[:2]-self.anchor[:2])>.002 or abs(g[2]-self.anchor[2])>.001 or abs(np.dot(g[3:7],self.anchor[3:7]))<np.cos(np.radians(1)):
    self.rest=0.;self.anchor=g[:7].copy();return None
  self.rest+=1/60
  if self.rest+1e-9<.5:return None
  xyzw=tuple(np.r_[g[:3],g[4:7],g[3]])
  self.latched=SupportLatch(float(frame.t_s),xyzw,tuple(frame.q[0]),tuple(frame.q[1]),self.rest,tuple(self.target));return self.latched

def replan_measured_receiver(latch:SupportLatch,current:MultiObjectFrame,*,native_guard_ok:bool,seed:int):
 """Use actual current readback (not nominal prediction), reject stale/repositioned support.
 Returns CPU geometric proposed suffix, not live admission; caller must bind source and run native guard.
 """
 need(native_guard_ok is True,'native guard stop')
 current.validate(('BlueBaseBlock','RedCubeMid','GreenCubeTop'),require_measured_kinematics=True)
 need(0<=current.t_s-latch.tick_s<=1/60+1e-6,'stale support frame')
 g=np.asarray(current.objects['GreenCubeTop']);pose=np.asarray(latch.pose_xyzw)
 now=np.r_[g[:3],g[4:7],g[3]]
 need(np.linalg.norm(now[:2]-pose[:2])<=.002 and abs(now[2]-pose[2])<=.001 and abs(np.dot(now[3:],pose[3:]))>=np.cos(np.radians(1)),'support pose drift')
 need(abs(g[2]-.020)<=.001 and tilt(g[3:7])<=2.,'existing pitched pickup solver assumes horizontal tabletop cube; reject tilted/raised measured support')
 need(stable(g) and .35<=pair(current,'GreenCubeTop','Table')<=.75 and np.max(current.object_pad_forces['GreenCubeTop'])<.05 and pair(current,'GreenCubeTop','BlueBaseBlock')<.05 and pair(current,'GreenCubeTop','RedCubeMid')<.05,'support no longer released/stable')
 need(np.max(abs(np.asarray(current.q[0])-latch.donor_q))<=.005 and np.max(abs(np.asarray(current.q[1])-latch.receiver_q))<=.005,'arm readback drift')
 emb=m.canonical_so101_embodiment();yaw=float(Rotation.from_quat(now[3:]).as_euler('zyx',degrees=True)[0])
 with m.use_arm_layout(emb.arm_layout_preset):
  pick=m._solve_pitched_top_pickup('right',tuple(now[:2]),yaw,lift_z_m=.145)
  via=np.asarray(emb.unfold_via_rad[:5]);r,events=m._build_arm_pick_to_prestage('right',np.asarray(current.q[1]),pick,via,seed=seed,initial_dwell=2)
  l=np.repeat(np.asarray(current.q[0])[None,:],len(r),axis=0);tape=np.column_stack([l,r])
  # Actual measured tower obstacles in native SG frame, upright tilt allowed only within original gate.
  verts=[]
  for name in ('BlueBaseBlock','RedCubeMid'):
   st=np.asarray(current.objects[name]);v=m._measured_base_transform_sg(tuple(np.r_[st[:3],st[4:7],st[3]]));verts.append(m._cube_verts(v))
  a=m._audit_bimanual_tape(tape,emb,right_carry_intervals=((events['grasp_locked'],len(tape)),),right_rels=(pick['rel_tcp_to_cube'],),static_obstacle_verts=tuple(verts))
  ff=m.audit_pickup_approach_fixed_finger(tape[:,6:11],'right',tuple(now[:2]),yaw-90,pre_pick_tick=events['pre_pick'],grasp_locked_tick=events['grasp_locked'])
  need(a['raw_bounds'] and a['max_arm_rate']<=.035+1e-6 and a['max_jaw_rate']<=.040+1e-6 and a['min_gripper_table_mm']>=9.1 and a['min_camera_table_mm']>=15. and a['min_inter_arm_mm']>=14. and a['min_concurrent_inter_arm_mm']>=25. and a['min_payload_bottom_mm']>=-3 and a['max_payload_obstacle_overlap_z_mm']<=3 and ff['min_full_approach_margin_mm']>=1. and ff['min_camera_cube_clr_mm']>=12.5,'measured receiver replan clearance')
  return tape,events,a,pick['rel_tcp_to_cube']
