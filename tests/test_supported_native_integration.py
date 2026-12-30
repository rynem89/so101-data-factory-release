import unittest,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from bimanual_so101.factory.tasks.supported_three.native_boundary import *
from bimanual_so101.factory.tasks.supported_three.prototype_v3 import rng_layout,preview
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_lane4_cooperative_bimanual_cpu import _make_frame,_safe_active_q,ADJ_PAIRS
from bimanual_so101.core.home_poses import home_pose_q_2x6
def wxyz(yaw):
 x=Rotation.from_euler('z',yaw,degrees=True).as_quat();return tuple(np.r_[x[3],x[:3]])
def f(t,b,r,g,q,*,bp=None,rp=None,gp=None,pairs=None,gy=0.,by=0.,ry=0.,effort=None):
 return _make_frame(t,blue_xyz=tuple(b),red_xyz=tuple(r),green_xyz=tuple(g),q=q,blue_wxyz=wxyz(by),red_wxyz=wxyz(ry),green_wxyz=wxyz(gy),blue_pads=bp,red_pads=rp,green_pads=gp,pair_forces=pairs,effort=effort)
LP=np.array([[.4,.4],[0,0.]])
RP=np.array([[0.,0.],[.4,.4]])
def pairs(b=.69,r=.49,g=.49,br=0.):
 return {('BlueBaseBlock','Table'):b,('RedCubeMid','Table'):r,('GreenCubeTop','Table'):g,('RedCubeMid','BlueBaseBlock'):br,('GreenCubeTop','BlueBaseBlock'):0.,('GreenCubeTop','RedCubeMid'):0.}
def create():
 e=m.canonical_so101_embodiment();return SupportedEvaluator(np.asarray(e.joint_limits_rad),ADJ_PAIRS)
class Test(unittest.TestCase):
 def test_actual_native_lifecycle(self):
  seed=991051;e=m.canonical_so101_embodiment();b,r,g,target,by,ry,gy=rng_layout(seed,'left');src={'red_source_xy_usd':list(r),'red_source_yaw_deg':ry,'green_source_xy_usd':list(g)}
  ev=create();h=BoundaryHook(src,seed);t=0.
  bi=np.r_[b,.02];ri=np.r_[r,.02];gi=np.r_[g,.02]
  ev.reset(f(t,bi,ri,gi,home_pose_q_2x6('folded_home_v1'),by=by,ry=ry,gy=gy),b,r,g,target,green_spawn_side='left',expected_blue_quat_wxyz=wxyz(by),expected_red_quat_wxyz=wxyz(ry),expected_green_quat_wxyz=wxyz(gy))
  with m.use_arm_layout(e.arm_layout_preset):
   s1=m._plan_stage1_concurrent(blue_xy_usd=b,blue_yaw_deg=by,red_xy_usd=r,red_yaw_deg=ry,target_xy_usd=target,emb=e,seed=seed)
  q1=s1['tape_12d'][-1].reshape(2,6);bc=np.r_[m.sg_xy_to_usd_xy(*s1['blue_release_sg'][:2,3]),.02]
  # Synthetic hardware boundaries, actual native reset + common guard + frame updates.
  for _ in range(34):
   t+=1/60;ev.update(f(t,np.r_[b,.09],np.r_[r,.115],gi,_safe_active_q('both'),bp=RP,rp=LP,pairs=pairs(b=0,r=0),gy=gy));self.assertIsNone(ev.failure)
  for _ in range(34):
   t+=1/60;fr=f(t,bc,np.r_[r,.115],gi,q1,rp=LP,pairs=pairs(r=0),gy=gy);ev.update(fr);self.assertIsNone(ev.failure)
  self.assertTrue(ev.flags['boundary1_base_settled'])
  n=len(s1['tape_12d']);p1=h.replan(0,ev,fr,n,n,MAX_STEPS);self.assertEqual(compute_phase2_tape_sha256(p1),ev.phase2_replan_info['phase_motion_sha256'])
  self.assertIsNone(ev.support_replan_info);self.assertTrue(h.has_pending(0,ev));n+=len(p1)
  # Source-disjoint geometry fixture from the real CPU planner; not live physical evidence.
  R=preview(seed);self.assertTrue(R['cpu_geometry_pass'])
  q2=p1[-1].reshape(2,6);mid=np.r_[R['mid_release_xy'],.06];gp=np.r_[R['support_xy'],.02];sy=R['support_yaw_deg']
  for _ in range(34):
   t+=1/60;fr=f(t,bc,mid,np.r_[gp[:2],.12],q2,gp=LP,pairs=pairs(b=1.18,r=0,g=0,br=.49),gy=sy);ev.update(fr);self.assertIsNone(ev.failure)
  for _ in range(34):
   t+=1/60;fr=f(t,bc,mid,gp,q2,pairs=pairs(b=1.18,r=0,br=.49),gy=sy);ev.update(fr);self.assertIsNone(ev.failure)
  self.assertIsNotNone(ev.support.latched)
  p2=h.replan(0,ev,fr,n,n,MAX_STEPS);self.assertEqual(compute_phase2_tape_sha256(p2),ev.support_replan_info['phase_motion_sha256']);n+=len(p2)
  q3=p2[-1].reshape(2,6)
  for _ in range(34):
   t+=1/60;fr=f(t,bc,mid,np.r_[gp[:2],.145],q3,gp=RP,pairs=pairs(b=1.18,r=0,g=0,br=.49),gy=sy);ev.update(fr);self.assertIsNone(ev.failure)
  self.assertTrue(ev.flags['boundary2_mid_settled'])
  p3=h.replan(0,ev,fr,n,n,MAX_STEPS);self.assertEqual(compute_phase2_tape_sha256(p3),ev.phase3_replan_info['phase_motion_sha256']);self.assertFalse(h.has_pending(0,ev))
  from bimanual_so101.factory.tasks.supported_three.support_certificate import validate_three_boundaries,native_certificate_fields
  actual=np.vstack([s1['tape_12d'],p1,p2,p3]);receipt=validate_three_boundaries(ev,actual,synthetic_fixture=True);self.assertEqual(receipt['suffixes_verified'],3)
  bad=actual.copy();bad[n-1,0]+=.01;self.assertRaises(ValueError,validate_three_boundaries,ev,bad,synthetic_fixture=True)
  # Finish synthetic native task score, exercise actual writer original acceptance preconditions.
  for _ in range(34):
   t+=1/60;ev.update(f(t,bc,mid,np.r_[mid[:2],.10],_safe_active_q('both'),pairs={('BlueBaseBlock','Table'):1.67,('RedCubeMid','BlueBaseBlock'):.98,('GreenCubeTop','RedCubeMid'):.49}));self.assertIsNone(ev.failure)
  for _ in range(64):
   t+=1/60;ev.update(f(t,bc,mid,np.r_[mid[:2],.10],home_pose_q_2x6('folded_home_v1'),pairs={('BlueBaseBlock','Table'):1.67,('RedCubeMid','BlueBaseBlock'):.98,('GreenCubeTop','RedCubeMid'):.49}));self.assertIsNone(ev.failure)
  self.assertTrue(ev.success)
  q=np.zeros_like(actual);o=np.zeros((len(actual),3,13));ts=np.arange(len(actual),dtype=float)/20
  for bt,snap in ((ev.replan1_boundary_tick,ev.replan1_boundary_snapshot),(ev.replan2_boundary_tick,ev.replan2_boundary_snapshot)):
   q[bt]=snap['q_12'];o[bt,0]=snap['base_state_xyzw'];ts[bt]=snap['t_s']
   if 'mid_state_xyzw' in snap:o[bt,1]=snap['mid_state_xyzw']
  sr=ev.support_replan_info;bt=sr['boundary_tick'];q[bt]=sr['q_12'];o[bt,2]=sr['current_green_state_xyzw'];ts[bt]=sr['t_s']
  mocked=dict(q_20hz=q,objects_20hz_xyzw=o,timestamps=ts,actions_12=actual,object_names=['BlueBaseBlock','RedCubeMid','GreenCubeTop'])
  fields,meta=native_certificate_fields(ev,mocked,len(actual));self.assertEqual(meta['supported_boundaries'],[571,1372,1539]);self.assertFalse(meta['stage2_export_qualified']);self.assertIn('supported_support_frames_json',fields)
  q[bt,0]+=.01;self.assertRaises(ValueError,native_certificate_fields,ev,mocked,len(actual));q[bt,0]-=.01
  print('NATIVE_BOUNDARY_HARNESS' ,len(s1['tape_12d']),len(p1),len(p2),len(p3),'total',n+len(p3),flush=True)
 def test_actual_native_common_guard_rejects_premature(self):
  ev=create();frame=f(1.,[0,0,.02],[0,0,.06],[0,0,.12],_safe_active_q('both'),gp=RP)
  self.assertIsNone(ev._check_common_guards(frame,stage=2,left_carrying=False,right_carrying=True,cograsp_mode=False,left_home_err_deg=20,right_home_err_deg=20));self.assertEqual(ev.failure,'supported_variant_premature_receiver_contact')
 def test_actual_native_common_guard_rejects_cograsp(self):
  ev=create();frame=f(1.,[0,0,.02],[0,0,.06],[0,0,.12],_safe_active_q('both'))
  self.assertIsNone(ev._check_common_guards(frame,stage=2,left_carrying=True,right_carrying=True,cograsp_mode=True,left_home_err_deg=20,right_home_err_deg=20));self.assertEqual(ev.failure,'supported_variant_no_cograsp')
if __name__=='__main__':unittest.main()
