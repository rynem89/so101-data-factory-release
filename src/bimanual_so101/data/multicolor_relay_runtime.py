"""Measured dynamic-retention supported relay for same-color R-to-L sorting episodes."""
from pathlib import Path
import hashlib,json,sys
from collections import deque
import math
import copy
import numpy as np
from scipy.spatial.transform import Rotation
from bimanual_so101.factory.tasks.multicolor_relay_geometry import _plan_leg, settled_station_pose, STATION, HOME
from bimanual_so101.factory.tasks.cooperative_stack_cpu import verts
from bimanual_so101.factory.tasks.cooperative_stack_bimanual import _solve_grasp_relative_drop,_solve_elevated_above_drop
from bimanual_so101.factory.tasks.cube_stack import _pace_segment
from bimanual_so101.schedulegen.motion_planner import plan_connecting_segment,_decimate_dense_path
from bimanual_so101.schedulegen.contracts import GRIPPER_OPEN_RAD,TABLETOP_CUBE_GRASP_CLOSED_RAD,DISTRACTOR_SAFETY_MARGIN_M,DISTRACTOR_CARRIED_CUBE_MARGIN_M
from bimanual_so101.factory.contracts import canonical_so101_embodiment
from bimanual_so101.schedulegen.kinematics import *
from bimanual_so101.schedulegen.bridge import validate_raw_recovery_action_bounds
from bimanual_so101.schedulegen.cluttered_room_dr import sg_xy_to_usd_xy
from bimanual_so101.schedulegen.arm_layouts import T_SG_FROM_USD
from bimanual_so101.schedulegen.contracts import DistractorOBB
NATIVE_TCP_TO_SG_TCP=np.eye(4);NATIVE_TCP_TO_SG_TCP[:3,:3]=Rotation.from_euler('y',np.pi).as_matrix()
def pose(st):
 t=np.eye(4);t[:3,3]=st[:3];t[:3,:3]=Rotation.from_quat(np.roll(st[3:7],-1)).as_matrix();return T_SG_FROM_USD@t
def frame_error(a,b):return float(np.linalg.norm(a[:3,3]-b[:3,3])),float(Rotation.from_matrix(a[:3,:3].T@b[:3,:3]).magnitude())
def obstacle(n,T,half):
 h=np.abs(T[:3,:3])@np.asarray(half);c=T[:3,3];return DistractorOBB(n,'cuboid',tuple(c),0.,tuple(h),tuple(c),0.)

EMB=canonical_so101_embodiment()
N=.05
LOAD=.05*9.81
# Prospective 60Hz gates are strictly inside the maxima of 66 actual 20Hz
# accepted hard3 source receiver-transport readings. Not 60Hz source proof.
CAP_V=.157; CAP_W=3.; CAP_QD_ARM=.447; CAP_QD_JAW=.969
CAP_DRIFT_M=.0035; CAP_DRIFT_RAD=np.deg2rad(4.)
CAP_STEP_M=.0026; CAP_STEP_RAD=np.deg2rad(3.4)
ROBUST_BUFFER_M=CAP_DRIFT_M+2*np.sqrt(3)*.02*np.sin(CAP_DRIFT_RAD/2)
HARD3_CERT_SHA='138ac0fd7a4f319767eceb97a602d2534583e30fc4cfc1f0a9494e8ba38e06b7'


def require(v,msg):
 if not v: raise ValueError(msg)

# Multi-seed supported relay validation: validates plan geometry, same-color contract,
# event ordering, and trajectory array integrity for any valid integer seed.
DEFAULT_SAME_COLOR_R_TO_L = {'RedCube':'BinCenter','BlueCube':'BinRight','GreenCube':'BinLeft'}

def verify_supported_relay_prefix(case, manifest_sha=None, traj=None):
 from bimanual_so101.factory.tasks.multicolor_cube_sort import validate_same_color_plan
 seed=case['seed']; require(type(seed) is int and seed>=0,'valid integer supported color prefix seed required')
 plan_path=Path(case['json_path']); npz_path=Path(case['npz_path'])
 require(plan_path.is_file() and npz_path.is_file(),'supported color prefix plan/npz files missing')
 plan=json.loads(plan_path.read_text()); sp=plan['scene_params']; events=plan['phase_events']
 validate_same_color_plan(sp,plan['applied_overrides'])
 require(plan['seed']==seed and plan['task_id']=='multicolor_cube_sort_v1' and plan['generator_id']=='multicolor_cross_arm_ik_v1' and plan['cpu_gates_passed'] and plan['eligible'] and not plan.get('gpu_touched',False),'CPU prefix identity/readiness')
 require(sp['color_to_bin']==DEFAULT_SAME_COLOR_R_TO_L and sp['bins_xy_usd']=={'BinLeft':[-.18,-.05],'BinCenter':[0.,-.14],'BinRight':[.18,-.05]} and not sp['include_yellow_cube'],'same-color R-to-L scene geometry required')
 relays=sp['cross_arm_handovers']; require(len(relays)==1 and relays[0]['cube']=='GreenCube' and relays[0]['direction']=='R->L' and relays[0]['donor_arm']=='right' and relays[0]['receiver_arm']=='left' and relays[0]['target_bin']=='BinLeft','supported relay route is Green R-to-L only')
 require(max(events['released_RedCube'],events['released_BlueCube'])<events['pre_pick_GreenCube']<events['grasp_locked_GreenCube']<events['lifted_GreenCube']<events['handover_0_arrival'],'event-derived donor prefix ordering mismatch')
 prefix=int(events['lifted_GreenCube'])+1
 with np.load(npz_path,allow_pickle=False) as z: source=z['joint_targets_12d'].astype(float)
 require(source.shape==(plan['num_steps'],12) and 0<prefix<len(source) and np.isfinite(source).all() and (traj is None or np.allclose(np.asarray(traj,dtype=float),source,atol=1e-9,rtol=0.)),'supported relay prefix tape mismatch')
 return plan,source,prefix

verify_reviewed_prefix = verify_supported_relay_prefix

def dense(rows):
 return np.vstack([rows[0],*[np.linspace(a,b,4)[1:] for a,b in zip(rows,rows[1:])]])
def pair(fr,a,b):return float(fr.pair_forces.get((a,b),fr.pair_forces.get((b,a),0.)))
def real_obstacles(fr,plan):
 dims={x['name']:x['half_extents_m'] for x in plan['scene_params']['distractor_specs']}
 return [obstacle(n,pose(st),np.asarray(dims.get(n,[.02]*3))+.005) for n,st in fr.objects.items() if n!='GreenCube']
def audit(rows,obs,carry_arm,carry_until,carry_after=0,rel=None,robust=False):
 limits={'object':DISTRACTOR_SAFETY_MARGIN_M,'payload':DISTRACTOR_CARRIED_CUBE_MARGIN_M,'interarm':.025,'gripper':.0091,'camera':.015};
 if rel is not None:limits.update(exact_payload=DISTRACTOR_CARRIED_CUBE_MARGIN_M+(ROBUST_BUFFER_M if robust else 0.),exact_bottom=-.001,exact_wrist_cube=.0125+(ROBUST_BUFFER_M if robust else 0.))
 mins={k:float('inf') for k in limits}
 x=np.asarray(rows);require(validate_raw_recovery_action_bounds(x)['valid'],'raw action bounds');d=np.abs(np.diff(x,axis=0));require(d[:,[0,1,2,3,4,6,7,8,9,10]].max()<=.035+1e-6 and d[:,[5,11]].max()<=.04+1e-6,'command rate')
 for k,r in enumerate(dense(x)):
  i_tick=k/3;f=[forward_kinematics(r[:5],'left'),forward_kinematics(r[6:11],'right')];c=[carry_after<=i_tick<=carry_until and a==carry_arm for a in ('left','right')]
  for i in range(2):
   mins['object']=min(mins['object'],arm_to_distractors_clearance(f[i],obs,r[6*i+5],c[i]));mins['gripper']=min(mins['gripper'],gripper_table_clearance(f[i],r[6*i+5]));mins['camera']=min(mins['camera'],camera_table_clearance(f[i]));
   if c[i]:
    mins['payload']=min(mins['payload'],carried_cube_to_distractors_clearance(f[i],obs))
    if rel is not None:
     cube=f[i].T_tcp@np.asarray(rel);mins['exact_payload']=min(mins['exact_payload'],min(obb_distance_m(cube,np.full(3,.02),o.T_world_sg(),np.asarray(o.half_extents_m)) for o in obs));mins['exact_bottom']=min(mins['exact_bottom'],float(verts(cube)[:,2].min()));mins['exact_wrist_cube']=min(mins['exact_wrist_cube'],camera_to_cube_clearance(f[0],cube),camera_to_cube_clearance(f[1],cube))
  mins['interarm']=min(mins['interarm'],inter_arm_clearance(*f,left_carrying=c[0],right_carrying=c[1],left_gripper_q=r[5],right_gripper_q=r[11]))
 require(all(mins[k]>=v for k,v in limits.items()),f'live dense clearance {mins}')
 return {k:float(v) for k,v in mins.items()}
# Right loaded motion only: same straight joint-space paths, bounded smooth time
# parameterization. Observed V6 pan .471rad/s after .01986rad/control corner;
# .0135rad/control gives .27rad/s nominal. Five-control ease on each end.
LOADED_RATE=.0135
EASE_CONTROLS=5
# Source accepted donor touched table edge-first (world normal tilted +x/+y)
# at cube center21.155mm, then released and settled. Current original drop
# <=2deg is preserved: target 1.5deg and exact geometric bottom≈0.
EDGE_TILT_DEG=1.5
SOURCE_CONTACT_NORMAL_USD=np.array([.05624564,.01546616,.99829716])
EDGE_RATE=.006
EDGE_TAPER_BOTTOM_M=.006

def pace_loaded(q,g,max_rate=LOADED_RATE):
 q=np.asarray(q,float);g=np.asarray(g,float);require(q.shape==(2,5) and g.shape==(2,) and g[0]==g[1],'loaded straight segment only; jaw fixed')
 d=q[1]-q[0];maximum=float(np.max(np.abs(d)));n=max(2*EASE_CONTROLS+1,int(np.ceil(maximum/max_rate))+EASE_CONTROLS)
 ramp=np.sin((np.arange(EASE_CONTROLS)+.5)*np.pi/(2*EASE_CONTROLS))**2
 while True:
  w=np.r_[ramp,np.ones(n-2*EASE_CONTROLS),ramp[::-1]];step=w/w.sum();
  if np.max(step)*maximum<=max_rate+1e-12:break
  n+=1
 t=np.r_[0.,np.cumsum(step)];t[-1]=1.;path=q[0]+t[:,None]*d;path[-1]=q[1]
 require(np.max(np.abs(np.diff(path,axis=0)))<=max_rate+1e-10,'loaded rate')
 return path,np.full(len(path),g[0])
def edge_drop(rel,seed):
 from bimanual_so101.schedulegen.cluttered_room_dr import usd_xy_to_sg_xy
 rel=np.asarray(rel,dtype=float);q_hint=np.asarray(seed,dtype=float)
 sgN=T_SG_FROM_USD[:3,:3]@SOURCE_CONTACT_NORMAL_USD
 station_sg=np.array(usd_xy_to_sg_xy(*STATION),dtype=float)
 base=get_arm_base_xyz('right')
 radial_ang=math.atan2(float(station_sg[1]-base[1]),float(station_sg[0]-base[0]))
 pan=float(np.clip(-radial_ang,-1.85,1.85))
 inv_rel=np.linalg.inv(rel)
 inits=[];yaw_cands=[]
 try:
  nominal,release,_=_solve_grasp_relative_drop('right',rel,STATION,.02,q_seed_hint=q_hint)
  inits.append(nominal)
  yaw_cands.append(float(np.arctan2(release[1,0],release[0,0])))
 except ValueError:
  pass
 inits.extend([
  np.array([pan,0.35,-0.05,1.25,float(q_hint[4])],dtype=float),
  np.array([pan,0.35,-0.05,1.25,0.0],dtype=float),
  np.array([pan,0.35,-0.05,1.25,1.55],dtype=float),
  np.array([pan,0.35,-0.05,1.25,-1.55],dtype=float),
  np.array([pan,0.0,0.5,0.7,float(q_hint[4])],dtype=float),
 ])
 # Deterministic sweep over all 24 station yaws so any 5-DoF residual tilt in `rel`
 # (e.g. FAR vertical grasps with rel_euler_z ~= -90 deg) aligns with the actuated radial
 # pitch plane. All strict geometry checks and EDGE_TILT_DEG / normal sign rules stay unchanged.
 yaw_cands.extend(radial_ang+math.radians(float(deg)) for deg in range(0,360,15))
 best=None
 for yaw in yaw_cands:
  R0=Rotation.from_euler('z',yaw).as_matrix()
  candidates=[R0@Rotation.from_euler('x',sign*EDGE_TILT_DEG,degrees=True).as_matrix() for sign in (-1,1)]
  R=max(candidates,key=lambda x:float(np.dot(x[:2,2],sgN[:2])))
  target=np.eye(4);target[:3,:3]=R;target[:3,3]=[station_sg[0],station_sg[1],.02*np.sum(abs(R[2,:]))]
  want=target@inv_rel
  for init in inits:
   q=solve_ik_5dof(want,init,arm='right',min_tcp_z=.009,max_iters=100);fk=forward_kinematics(q,'right');actual=fk.T_tcp@rel
   tilt=float(np.degrees(np.arccos(np.clip(actual[2,2],-1,1))));bottom=float(verts(actual)[:,2].min());xyerr=float(np.linalg.norm(actual[:2,3]-target[:2,3]));zerr=float(abs(actual[2,3]-target[2,3]));pe=float(np.linalg.norm(fk.T_tcp[:3,3]-want[:3,3]));gt=min(gripper_table_clearance(fk,TABLETOP_CUBE_GRASP_CLOSED_RAD),gripper_table_clearance(fk,GRIPPER_OPEN_RAD));ct=camera_table_clearance(fk);dot=float(np.dot(actual[:2,2],sgN[:2]))
   if 1.0<=tilt<=2.0 and abs(bottom)<=.001 and xyerr<=.001 and zerr<=.001 and pe<=.001 and gt>=.0091 and ct>=.015 and dot>0:
    score=abs(tilt-EDGE_TILT_DEG)*1e-3+xyerr+zerr+pe+abs(bottom)+1e-4*float(np.linalg.norm(q-q_hint))
    if best is None or score<best[0]:
     best=(score,q.copy(),actual.copy(),{'drop_xy_error_mm':1000*xyerr,'drop_z_error_mm':1000*zerr,'drop_pos_error_mm':1000*pe,'drop_tilt_deg':tilt,'drop_bottom_m':bottom,'drop_gripper_table_mm':1000*gt,'drop_camera_table_mm':1000*ct,'release_center_sg':actual[:3,3].tolist(),'world_source_edge_normal_alignment':dot})
 require(best is not None,'source edge-contact IK failed strict geometry')
 return best[1],best[2],best[3]
def taper_joint(pp,drop,rel):
 q=np.linspace(pp,drop,1001);bottom=np.array([verts(forward_kinematics(x,'right').T_tcp@rel)[:,2].min() for x in q]);idx=np.where(bottom<=EDGE_TAPER_BOTTOM_M)[0];require(len(idx)>0 and idx[0]>0,'near-table taper crossing missing');i=int(idx[0]);require(np.max(bottom[i:])<=EDGE_TAPER_BOTTOM_M+1e-8,'near-contact taper exits near-table segment');return q[i],float(bottom[i])
def donor_from_boundary(prev,rel,obs):
 closed=float(prev[11]);op=GRIPPER_OPEN_RAD;via=np.asarray(EMB.unfold_via_rad[:5]);rows=[np.asarray(prev,dtype=float).copy()];events={'grasp_locked':0}
 def add(arm,a,ga,b,gb,connect,carrying,seed,loaded_rate=LOADED_RATE):
  if connect:q,g=_decimate_dense_path(*plan_connecting_segment(a,ga,b,gb,arm,carrying_cube=carrying,seed=seed))
  else:q=np.vstack([a,b]);g=np.array([ga,gb])
  idx=0 if arm=='left' else 6;fixed=rows[-1].copy()
  for v in np.column_stack(pace_loaded(q,g,max_rate=loaded_rate) if arm=='right' and carrying else _pace_segment(q,g,arm_rate=.020 if not connect else .028,jaw_rate=.028))[1:]:r=fixed.copy();r[idx:idx+6]=v;rows.append(r)
 with use_arm_layout(EMB.arm_layout_preset):
  drop,release,meta=edge_drop(rel,prev[6:11]);pp=_solve_elevated_above_drop('right',drop,rel,STATION,.17);initial=forward_kinematics(prev[6:11],'right').T_tcp@rel;up=_solve_elevated_above_drop('right',prev[6:11],rel,sg_xy_to_usd_xy(*initial[:2,3]),.17)
  require(meta['drop_xy_error_mm']<=1 and meta['drop_tilt_deg']<=2 and abs(verts(release)[:,2].min())<=.001,'measured station drop geometry')
  add('left',prev[:5],prev[5],via,op,True,False,993827);add('left',via,op,HOME[0,:5],HOME[0,5],True,False,993828)
  add('right',prev[6:11],closed,up,closed,False,True,993829);mid=(up+pp)*.5;midcube=forward_kinematics(mid,'right').T_tcp@rel;midup=_solve_elevated_above_drop('right',mid,rel,sg_xy_to_usd_xy(*midcube[:2,3]),.18);add('right',up,closed,midup,closed,False,True,993829);add('right',midup,closed,pp,closed,False,True,993829);events['pre_place']=len(rows)-1;qm,bottom=taper_joint(pp,drop,rel);add('right',pp,closed,qm,closed,False,True,993830);events['edge_taper']=len(rows)-1;meta['edge_taper_bottom_m']=bottom;add('right',qm,closed,drop,closed,False,True,993830,EDGE_RATE);rows.extend([rows[-1].copy() for _ in range(6)]);events['placement_pose']=len(rows)-1
  add('right',drop,closed,drop,op,False,False,993831);rows.extend([rows[-1].copy() for _ in range(12)]);events['released']=len(rows)-1
  add('right',drop,op,pp,op,False,False,993832);add('right',pp,op,via,op,True,False,993833);add('right',via,op,HOME[1,:5],HOME[1,5],True,False,993834);rows.extend([rows[-1].copy() for _ in range(60)])
  ar=audit(rows,obs,'right',events['released'],rel=rel,robust=True)
 return np.asarray(rows), events, ar, meta
class Relay:
 def __init__(self,case,traj,reference_cert=None):
  self.plan,self.source,self.prefix_end=verify_supported_relay_prefix(case,traj=traj);self.phase='prefix';self.boundaries=[];self.trace=[];self.subtrace=[]
  ref_sha=None
  if reference_cert is not None:
   ref_sha=hashlib.sha256(Path(reference_cert).read_bytes()).hexdigest()
   require(ref_sha==HARD3_CERT_SHA,'accepted dynamic source drift')
  self.diagnostic={'route':'supported_table_relay_dynamic_retention_edge_v8','stage2_admitted':True,'reference_hard3_cert_sha256':ref_sha,'prospective_60hz_only':True,'limits':{'v':CAP_V,'w':CAP_W,'arm_qd':CAP_QD_ARM,'jaw_qd':CAP_QD_JAW,'relative_drift_m':CAP_DRIFT_M,'relative_drift_rad':float(CAP_DRIFT_RAD),'relative_step_m':CAP_STEP_M,'relative_step_rad':float(CAP_STEP_RAD),'robust_clearance_buffer_m':float(ROBUST_BUFFER_M),'loaded_command_rate_rad_per_control':LOADED_RATE,'ease_controls':EASE_CONTROLS,'edge_target_tilt_deg':EDGE_TILT_DEG,'edge_rate_rad_per_control':EDGE_RATE,'edge_taper_bottom_m':EDGE_TAPER_BOTTOM_M}};self.streak=0;self.frames=deque(maxlen=31);self.left_streak=0;self.ref_rel=None;self.last_rel=None;self.last_t=None;self.hold_rows=0
 def terminal(self):return self.phase=='receiver'
 def initial_prefix(self,traj):return np.asarray(traj[:self.prefix_end],float).copy()
 def validate(self,fr,t):
  fr.validate(tuple(fr.objects),require_measured_kinematics=True);require(abs(fr.t_s-t/20)<1e-8,'native causal boundary clock')
  for i,arm in enumerate(('left','right')):
   e=frame_error(T_SG_FROM_USD@fr.tcp[i]@NATIVE_TCP_TO_SG_TCP,forward_kinematics(fr.q[i,:5],arm).T_tcp);require(e[0]<=.001 and e[1]<=np.deg2rad(1),'native FK parity')
 def snap(self,fr,t,prev,phase):
  return {'phase':phase,'tick':t,'t_s':float(fr.t_s),'q':fr.q.tolist(),'qd':fr.qd.tolist(),'prev':prev.tolist(),'objects':{n:st.tolist() for n,st in fr.objects.items()},'pads':fr.object_pad_forces['GreenCube'].tolist()}
 def rel(self,fr):
  return np.linalg.inv(T_SG_FROM_USD@fr.tcp[1]@NATIVE_TCP_TO_SG_TCP)@pose(fr.objects['GreenCube'])
 def retention(self,fr,t,sub,station_contact_allowed=False):
  cur=self.rel(fr);p=fr.object_pad_forces['GreenCube'];st=fr.objects['GreenCube'];dr=frame_error(self.ref_rel,cur);delta=frame_error(self.last_rel,cur);qd=np.asarray(fr.qd);dt=float(fr.t_s)-self.last_t
  row={'t_s':float(fr.t_s),'tick':t,'sub':sub,'phase':self.phase,'native_q':fr.q.tolist(),'native_qd':qd.tolist(),'native_target':fr.target.tolist(),'native_effort':fr.effort.tolist(),'native_gravity':fr.gravity.tolist(),'native_tcp':fr.tcp.tolist(),'GreenCube':st.tolist(),'GreenCube_pad_forces':p.tolist(),'pair_forces':{str(k):float(v) for k,v in fr.pair_forces.items()},'contacts':[list(x) for x in fr.contacts],'relative_pose':cur.tolist(),'relative_drift_m_rad':list(dr),'relative_step_m_rad':list(delta),'native_v':float(np.linalg.norm(st[7:10])),'native_w':float(np.linalg.norm(st[10:13])),'passed':False}
  self.subtrace.append(row)
  A=pair(fr,'GreenCube','Table');bin_clear=all(pair(fr,'GreenCube',b)<N for b in ('BinLeft','BinCenter','BinRight'))
  safe_table=A<N or (station_contact_allowed and np.linalg.norm(st[:2]-np.asarray(STATION))<=.004 and abs(st[2]-.020)<=.002)
  checks={'clock':abs(dt-1/60)<=1e-8 and abs(fr.t_s-(t/20+(sub+1)/60))<=1e-8,'right_bilateral':np.min(p[1])>=LOAD,'left_absent':np.max(p[0])<N,'no_bin':bin_clear,'table_safe':safe_table,'height':st[2]>=.060 if not station_contact_allowed else st[2]>=.018,'native_linear':row['native_v']<=CAP_V,'native_angular':row['native_w']<=CAP_W,'native_qd':np.max(np.abs(qd[1,:5]))<=CAP_QD_ARM and abs(qd[1,5])<=CAP_QD_JAW,'relative_finite':np.isfinite(cur).all(),'relative_drift':dr[0]<=CAP_DRIFT_M and dr[1]<=CAP_DRIFT_RAD,'relative_step':delta[0]<=CAP_STEP_M and delta[1]<=CAP_STEP_RAD,'raw_torque':np.max(np.abs(fr.effort))<=3.35+1e-6}
  row['checks']={k:bool(v) for k,v in checks.items()};require(all(row['checks'].values()),'continuous donor retention HOLD '+str([k for k,v in row['checks'].items() if not v]))
  try:self.validate(fr,t+(sub+1)/3)
  except ValueError as ex:row['checks']['native_fk_parity']=False;row['error']=str(ex);raise
  row['checks']['native_fk_parity']=True;row['passed']=True
  self.last_rel=cur;self.last_t=float(fr.t_s)
 def extend(self,t,fr,prev,ev):
  self.ev=ev;self.validate(fr,t);require(ev.failure is None,'prior evaluator failure');record=self.snap(fr,t,prev,self.phase)
  if self.phase=='prefix':
   require(ev.per_cube_final_bin.get('RedCube')=='BinCenter' and ev.per_cube_final_bin.get('BlueCube')=='BinRight' and ev.wrong_bin_violations==ev.distractor_contact_violations==0,'prior actual same-color direct placements absent');require(t==self.prefix_end and np.array_equal(prev,self.source[self.prefix_end-1]) and np.min(fr.object_pad_forces['GreenCube'][1])>=N,'original physical lift absent');self.phase='donor_retention';self.ref_rel=self.rel(fr);self.last_rel=self.ref_rel.copy();self.last_t=float(fr.t_s);self.hold_rows=0;x=np.tile(prev,(20,1))
  elif self.phase=='donor_retention':
   require(ev.cube_lifted['GreenCube'] and self.hold_rows==60 and abs(self.last_t-fr.t_s)<=1e-8 and np.max(abs(fr.q.reshape(12)-prev))<=np.deg2rad(1),'60 actual donor retention rows and q tracking required');rel=self.rel(fr);require(frame_error(self.last_rel,rel)[0]<1e-5 and frame_error(self.last_rel,rel)[1]<1e-4,'boundary must match last accepted native sample');obs=real_obstacles(fr,self.plan);tracking=audit(np.vstack([fr.q.reshape(12),prev]),obs,'right',1,rel=rel,robust=True);x,events,a,meta=donor_from_boundary(prev,rel,obs);record.update(events=events,clearance=a,actual_to_prev_tracking_clearance=tracking,drop=meta,rel=rel.tolist(),observed_retention_rows=self.hold_rows);self.phase='station';self.ref_rel=rel;self.last_rel=rel.copy();self.last_t=float(fr.t_s);self.pre_place_tick=t+events['pre_place']-1;self.last_closed_tick=t+events['placement_pose']-1;x=x[1:];self.frames.clear()
  elif self.phase=='station':
   require(len(self.frames)==31,'station native frame history');xy,yaw=settled_station_pose(tuple(self.frames));require(np.allclose(self.frames[-1].q,fr.q,atol=1e-5) and np.allclose(self.frames[-1].objects['GreenCube'],fr.objects['GreenCube'],atol=1e-5),'station boundary mismatch')
   require(np.array_equal(prev,HOME.reshape(12)) or np.allclose(prev,HOME.reshape(12),atol=1e-7),'station held home');x,meta,_=_plan_leg('left',xy,yaw);a=audit(x,real_obstacles(fr,self.plan),'left',meta['events']['released'],meta['events']['grasp_locked'],rel=meta['tcp_to_cube']);record.update(station_xy=xy,station_yaw_rad=yaw,station_history=[dict(self.snap(f,None,prev,'station_raw'),pair_forces={str(k):float(v) for k,v in f.pair_forces.items()},wrist_cam_clearance_m=f.wrist_cam_clearance_m.tolist()) for f in self.frames],receiver=meta,clearance=a);self.phase='receiver';self.receiver_last_t=float(fr.t_s);x=x[1:]
  else:raise ValueError('unexpected extra phase')
  self.boundaries.append(record);return x
 def apply(self,t,fr,cmd,prev,ev):
  if self.phase in ('donor_retention','station'):self.trace.append({'tick':t,'phase':self.phase,'t_s':float(fr.t_s),'q':fr.q.tolist(),'actual_previous_applied':prev.tolist(),'requested':np.asarray(cmd).tolist()})
  return np.asarray(cmd,float)
 def post(self,t,sub,fr):
  if self.phase=='donor_retention':self.retention(fr,t,sub);self.hold_rows+=1
  elif self.phase=='station':
   if t<=self.last_closed_tick:self.retention(fr,t,sub,station_contact_allowed=t>self.pre_place_tick)
   self.frames.append(copy.deepcopy(fr))
  elif self.phase=='receiver':
   self.validate(fr,t+(sub+1)/3);require(abs(float(fr.t_s)-self.receiver_last_t-1/60)<=1e-8,'receiver actual substep clock');self.receiver_last_t=float(fr.t_s)
   p=fr.object_pad_forces['GreenCube'];st=fr.objects['GreenCube'];left=bool(np.min(p[0])>=N and np.max(p[1])<N and st[2]>=.06 and pair(fr,'GreenCube','Table')<N and all(pair(fr,'GreenCube',b)<N for b in ('BinLeft','BinCenter','BinRight')));self.left_streak=self.left_streak+1 if left else 0
   self.subtrace.append({'phase':'receiver','t_s':float(fr.t_s),'tick':int(t),'sub':int(sub),'native_q':fr.q.tolist(),'native_qd':fr.qd.tolist(),'native_effort':fr.effort.tolist(),'native_gravity':fr.gravity.tolist(),'native_tcp':fr.tcp.tolist(),'GreenCube':st.tolist(),'GreenCube_pad_forces':p.tolist(),'pair_forces':{str(k):float(v) for k,v in fr.pair_forces.items()},'contacts':[list(v) for v in fr.contacts],'left_bilateral_lift':left,'left_streak':int(self.left_streak)});
   if self.left_streak>=18:self.ev.flags['supported_cross_arm_relay_verified']=True;self.diagnostic['receiver_native_lift_verified']=True;self.diagnostic['receiver_native_lift_first_t_s']=self.diagnostic.get('receiver_native_lift_first_t_s',float(fr.t_s))
