"""Port of the native source-specific physically passed handled-box evaluator.
Only local bundle injection changed; guard thresholds and physical state checks retained.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .bundle import DYN,STATIC,BODIES,TOTAL_MG,PHASES,HOME,MARKS,need
START=np.array([0.,-.15,0.]);GOAL=np.array([0.,0.,.12]);ROT=Rotation.identity();SCALE=.8;BALLS=[]
ADJ={frozenset(x) for x in [('base','shoulder'),('shoulder','upper_arm'),('upper_arm','lower_arm'),('lower_arm','wrist'),('wrist','gripper'),('gripper','jaw')]}
def R(wxyz):return Rotation.from_quat(np.asarray(wxyz)[[1,2,3,0]]).as_matrix()
def T(st):
 a=np.eye(4);a[:3,:3]=R(st[3:7]);a[:3,3]=st[:3];return a
def load_nut(bundle):
 from pxr import Usd,UsdGeom
 p=Usd.Stage.Open(str(bundle.file('Nut.usda')));return np.concatenate([np.asarray(UsdGeom.Mesh(x).GetPointsAttr().Get(),dtype=np.float64) for x in p.Traverse() if x.IsA(UsdGeom.Mesh)])
def source_geometry(objects,nut):
 """Actual WXYZ root poses; exact source centre escape and stricter shape extent.
 Cavity .24x.104 outer, 8mm wall and floor; 1.5mm measured contact allowance."""
 b=objects['Box'];rb=R(b[3:7]);escaped=[];extent_errors=[];surfaces={}
 for n in DYN[1:]:
  s=objects[n];v=(s[:3]-b[:3])@rb
  rad=(.017/2 if n.startswith('Nut') else BALLS[int(n[4:])][2])*SCALE
  if abs(v[0])>.12+rad/2 or abs(v[1])>.052+rad/2 or v[2]<-rad/2:escaped.append(n)
  if n.startswith('Nut'):
   world=nut@R(s[3:7]).T+s[:3];local=(world-b[:3])@rb;lo=local.min(0);hi=local.max(0);surfaces[n]=world
  else:lo=v-rad;hi=v+rad;surfaces[n]=s[:3][None,:]
  # Open upper face: top surfaces may rise above wall; centre must remain within cavity
  # and shapes not cross floor or lateral solid wall. No claim lid or support attachment.
  if np.any(lo[:2]<-np.array([.112,.044])-.0015) or np.any(hi[:2]>np.array([.112,.044])+.0015) or lo[2]<.008-.0015:extent_errors.append(n)
 return escaped,extent_errors,surfaces
class BoxEval:
 def __init__(self,model,bundle,*,start_pos=None,tapes=None):
  base_tapes,self.bases,self.relative=bundle.plan()
  self.tapes=base_tapes if tapes is None else {p:np.asarray(tapes[p],dtype=np.float64).copy() for p in PHASES}
  self.start_pos=START.copy() if start_pos is None else np.asarray(start_pos,dtype=np.float64).copy()
  self.model=model;self.nut=load_nut(bundle);self.index=0;self.phase=PHASES[0];self.failure=None;self.load=None;self.last=None;self.pad_run=0;self.lifted=False;self.carried=False;self.released=False;self.place_run=0;self.place_reference=None;self.max_surface=0.;self.max_attempt_surface=0.;self.trace=[];self.boundaries=[];self.reset_rows=0
 def _fail(self,why):
  if self.failure is None:self.failure=str(why)
 def _base(self,fr):
  from bimanual_so101.core.task_contract import STRICT_EFFORT_LIMIT_NM,STRICT_SPEED_LIMIT_RAD_S
  fr.validate(DYN,require_measured_kinematics=True)
  need(np.max(np.abs(fr.effort))<=STRICT_EFFORT_LIMIT_NM+.000001 and np.max(np.abs(fr.qd))<=STRICT_SPEED_LIMIT_RAD_S,'native effort/speed')
  lim=self.model.limits;need(np.all(fr.q>=lim[:,0]-1e-6) and np.all(fr.q<=lim[:,1]+1e-6),'joint position')
  need(self.load is not None and all(np.isfinite(v) for v in self.load.values()),'missing native support')
  esc,extent,surf=source_geometry(fr.objects,self.nut);need(not esc,'source_escaped:'+','.join(esc));need(not extent,'source_shape_extent:'+','.join(extent))
  for a,b,f in fr.contacts:
   if f<.05:continue
   if '/' in a:
    side,body=a.split('/')
    if body=='base' and b in ('PedestalL' if side=='left' else 'PedestalR',):continue
    if '/' in b:
     oth,ob=b.split('/')
     if side==oth and frozenset((body,ob)) in ADJ:continue
    if b=='Box' and body in ('gripper','jaw') and self.phase in ('close','lift','carry','lower','release'):continue
    raise RuntimeError(f'forbidden_contact:{a}:{b}')
   if a=='Box' and b in DYN[1:]:continue
   if a in DYN[1:] and b in DYN[1:]:continue
   if a=='Box' and b=='Table' and not self.lifted and self.phase in ('approach','descend','close','lift'):continue
   if a=='Box' and b=='Shelf' and self.phase in ('lower','release','retreat','home') and abs(fr.objects['Box'][2]-GOAL[2])<.006:continue
   raise RuntimeError(f'forbidden_contact:{a}:{b}')
  return surf
 def reset(self,fr):
  self._base(fr);b=fr.objects['Box']
  need(np.linalg.norm(b[:2]-self.start_pos[:2])<.004 and abs(b[2])<.003 and np.linalg.norm(b[7:10])<.01 and np.linalg.norm(b[10:13])<.1,'reset box drift/rest')
  need(max(np.linalg.norm(fr.objects[n][7:10]) for n in DYN[1:])<.01,'reset loose linear')
  need(self.load['table_z']>.8*TOTAL_MG and self.load['shelf_norm']<.05,'reset support')
  self.last=fr
 def update(self,fr):
  if self.failure:return
  try:
   surf=self._base(fr);b=fr.objects['Box'];pads=fr.object_pad_forces['Box'];bilat=(pads>=.05).all(1);self.pad_run=self.pad_run+1 if bilat.all() else 0
   if self.phase in ('lift','carry','lower'):
    need(bilat.all(),'lost_one_of_four_box_pad_loads')
    pred=[fr.tcp[i]@np.linalg.inv(self.relative[i]) for i in range(2)];pair_dist=np.linalg.norm(pred[0][:3,3]-pred[1][:3,3]);pair_angle=np.linalg.norm(Rotation.from_matrix(pred[0][:3,:3].T@pred[1][:3,:3]).as_rotvec())
    need(pair_dist<=.006 and pair_angle<=np.deg2rad(5),'measured_bimanual_rigid_disagreement')
    need(max(np.linalg.norm(p[:3,3]-b[:3]) for p in pred)<=.012,'measured_box_hand_drift')
    if b[2]>=.03 and self.load['table_norm']<.05:self.lifted=True
   if self.phase in ('carry','lower') and self.lifted:need(self.load['table_norm']<.05,'table_contact_after_lift')
   if self.phase=='carry' and np.linalg.norm(b[:2]-GOAL[:2])<=.018:self.carried=True
   if self.phase in ('release','retreat','home'):
    need(self.load['shelf_z']>.8*TOTAL_MG and self.load['table_norm']<.05,'lost_measured_shelf_support')
   if self.phase in ('retreat','home'):
    need(np.max(pads)<.05,'box_not_released');self.released=True
   loose_linear=max(np.linalg.norm(fr.objects[n][7:10]) for n in DYN[1:]);loose_spin=max(np.linalg.norm(fr.objects[n][10:13]) for n in DYN[1:])
   goal=(self.phase=='home' and self.lifted and self.carried and self.released and np.max(np.abs(fr.q.reshape(12)-HOME))<=.05 and abs(b[2]-GOAL[2])<=.004 and np.all(np.abs(b[:2]-GOAL[:2])<=np.array([.015,.018])) and np.linalg.norm(Rotation.from_matrix(ROT.as_matrix().T@R(b[3:7])).as_rotvec())<=np.deg2rad(5) and np.linalg.norm(b[7:10])<.01 and np.linalg.norm(b[10:13])<.1 and loose_linear<.01)
   if goal:
    if self.place_reference is None:self.place_reference=surf;self.max_surface=0.
    dx=max(float(np.max(np.linalg.norm(v-self.place_reference[n],axis=1))) for n,v in surf.items());self.max_surface=max(self.max_surface,dx);self.max_attempt_surface=max(self.max_attempt_surface,dx)
    if dx>.002:self.place_run=0;self.place_reference=None;self.max_surface=0.
    else:self.place_run+=1
   else:self.place_run=0;self.place_reference=None;self.max_surface=0.
   self.trace.append({'t':fr.t_s,'phase':self.phase,'objects':{n:s.tolist() for n,s in fr.objects.items()},'q':fr.q.tolist(),'qd':fr.qd.tolist(),'pads':pads.tolist(),'support':self.load.copy(),'loose_linear_m_s':float(loose_linear),'loose_spin_rad_s':float(loose_spin),'place_run':self.place_run})
   self.last=fr
  except Exception as e:self._fail(str(e))
 @property
 def success(self):return self.failure is None and self.place_run>=121 and self.max_surface<=.002 and self.lifted and self.carried and self.released
 def step_tape(self,i):
  name=PHASES[i];a=self.tapes[name]
  hold={'close':10,'lift':6,'carry':6,'lower':20,'release':6,'home':40}.get(name,0)
  return np.vstack([a,np.tile(a[-1],(hold,1))]) if hold else a
 def pending(self,i,ev):return self.index+1<len(PHASES)
 def advance(self,i,ev,fr,tick,prior,maxsteps):
  need(ev is self and self.failure is None,'failed evaluator')
  nxt=self.index+1;n=PHASES[nxt];b=fr.objects['Box'];pads=fr.object_pad_forces['Box']
  need(np.max(np.abs(fr.q.reshape(12)-self.tapes[self.phase][-1]))<.075,'measured tracking outside source anchor')
  if n=='lift':need(self.pad_run>=12 and (pads>=.05).all(),'both arms bilateral grip absent')
  if n=='carry':need(self.lifted and b[2]>.10 and self.pad_run>=12,'actual shared lift absent')
  if n=='lower':need(self.carried and self.pad_run>=12,'actual shared transport absent')
  if n=='release':need(self.lifted and self.carried and self.pad_run>=12 and self.load['shelf_z']>.8*TOTAL_MG and abs(b[2]-GOAL[2])<=.004 and np.all(np.abs(b[:2]-GOAL[:2])<=np.array([.015,.018])),'actual measured support placement absent')
  if n=='retreat':need(self.load['shelf_z']>.8*TOTAL_MG and np.max(pads)<.05,'unsupported or unreleased box')
  self.index=nxt;self.phase=n;self.boundaries.append({'tick':tick,'phase':n,'actual_q':fr.q.tolist(),'box':b.tolist(),'pads':pads.tolist(),'support':self.load.copy()});return self.step_tape(nxt)

class ReleaseBoxEval(BoxEval):
 def __init__(self,model,bundle,*,start_pos=None,tapes=None):
  super().__init__(model,bundle,start_pos=start_pos,tapes=tapes);self.release_marks=MARKS.copy();self.release_samples=0;self.right_clear_run=0;self.both_clear_run=0;self.release_events=[];self.lower_support_run=0
 def update(self,fr):
  super().update(fr)
  if self.failure:return
  if self.phase=='lower':
   b=fr.objects['Box'];stable=self.load['shelf_z']>.8*TOTAL_MG and self.load['table_norm']<.05 and np.linalg.norm(b[7:10])<.01 and np.linalg.norm(b[10:13])<.1 and (fr.object_pad_forces['Box']>=.05).all();self.lower_support_run=self.lower_support_run+1 if stable else 0
  if self.phase!='release':return
  try:
   self.release_samples+=1;p=np.asarray(fr.object_pad_forces['Box']);n=self.release_samples;at={k:v*6 for k,v in self.release_marks.items()}
   right_unloaded=bool(np.max(p[1])<.05);both_unloaded=bool(np.max(p)<.05)
   self.right_clear_run=self.right_clear_run+1 if right_unloaded else 0;self.both_clear_run=self.both_clear_run+1 if both_unloaded else 0
   if n<=at['right_clear_hold_end']:need((p[0]>=.05).all(),'left holder lost bilateral during source right-first release')
   if n==at['right_open_hold_end']:need(p[1,1]<.05 and abs(fr.q[1,5]-.16)<.02,'right jaw not actually open/unloaded')
   if n==at['right_clear_hold_end']:need(self.right_clear_run>=12,'right holder not physically cleared before left release')
   if n>at['right_clear_hold_end']:need(right_unloaded,'right holder recontact after clearance')
   if n==at['left_open_hold_end']:need(p[0,1]<.05 and abs(fr.q[0,5]-.16)<.02,'left jaw not actually open/unloaded')
   if n>=at['left_clear_hold_end']:need(self.both_clear_run>=12,'both holders not physically cleared')
   if n in at.values():self.release_events.append({'native_release_sample':n,'actual_q':fr.q.tolist(),'pads':p.tolist(),'support':self.load.copy(),'right_clear_run':self.right_clear_run,'both_clear_run':self.both_clear_run})
  except Exception as e:self._fail(str(e))

 def advance(self,i,ev,fr,tick,prior,maxsteps):
  if self.phase=='lower':need(self.lower_support_run>=60,'source support not stable for real 0.5s before release')
  return super().advance(i,ev,fr,tick,prior,maxsteps)
