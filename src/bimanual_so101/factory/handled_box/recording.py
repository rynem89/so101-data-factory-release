"""Same-clock three-camera diagnostic; never creates a LeRobot training dataset."""
import hashlib,json,subprocess
from pathlib import Path
import numpy as np
from .bundle import need,sha,HOME,DYN
CAMERAS=('overview','left_wrist','right_wrist')
def vector(x):
 a=np.asarray(x,dtype=np.float32);need(a.shape==(12,) and np.isfinite(a).all(),'invalid actual 12D vector');return a.copy()
class DiagnosticRecorder:
 def __init__(self,out,writer_factory=None):
  self.out=Path(out);self.rows=[];self.writers={};self.rgb_samples={n:[] for n in CAMERAS};self.sample_ticks=[]
  if writer_factory is None:
   from bimanual_so101.data.lerobot_v3_exporter import StreamingMP4Writer
   writer_factory=lambda p:StreamingMP4Writer(p,width=480,height=480,fps=20,allow_stub=False,threads=2)
  self.factory=writer_factory
 def capture(self,physics_step,camera_rgb,q,qd,requested_native_target,objects_xyzw):
  # Called immediately before the first guarded native write, never after its sim.step.
  expected=240+6*len(self.rows)
  need(type(physics_step) is int and physics_step==expected,'noncontiguous pre-action physics clock')
  need(set(camera_rgb)==set(CAMERAS),'missing camera frame')
  obj=np.asarray(objects_xyzw,dtype=np.float32);need(obj.shape==(21,13) and np.isfinite(obj).all(),'invalid actual pre-action object state')
  sample=len(self.rows)%20==0
  if sample:self.sample_ticks.append(len(self.rows))
  row={'objects_xyzw':obj.copy(),'physics_step':physics_step,'q':vector(q),'qd':vector(qd),'write_target':vector(requested_native_target),'rgb_sha256':{}}
  for n in CAMERAS:
   rgb=np.asarray(camera_rgb[n]);need(rgb.shape==(480,480,3) and rgb.dtype==np.uint8,'invalid camera RGB shape/dtype '+n)
   a=np.ascontiguousarray(rgb);row['rgb_sha256'][n]=hashlib.sha256(a.tobytes()).hexdigest()
   if sample:self.rgb_samples[n].append(a.copy())
   if n not in self.writers:self.writers[n]=self.factory(self.out/(n+'.mp4'))
   self.writers[n].write_frame(a)
  self.rows.append(row)
 def close(self):
  errors=[]
  for n,w in self.writers.items():
   try:w.close()
   except BaseException as e:errors.append((n,repr(e)))
  need(not errors,'video writer failed '+str(errors))
 def validate(self,res,actual_physics_steps,certified):
  # Never make labels or dataset metadata from failed/partial runs.
  need(certified and res['guard_fail']==[None],'physical certification HOLD')
  q=np.asarray(res['rec_q20'][0],dtype=np.float32);qd=np.asarray(res['rec_qd20'][0],dtype=np.float32);actions=np.asarray(res['rec_a12'][0],dtype=np.float32);applied=np.asarray(res['rec_applied12'][0],dtype=np.float32);state36=np.asarray(res['rec_s36'][0],dtype=np.float32);ts=np.asarray(res['rec_ts'][0],dtype=np.float64);ticks=np.asarray(res['rec_tick_id'][0]);n=len(q)
  need(0<n==len(self.rows)==len(qd)==len(actions)==len(applied)==len(state36)==len(ts)==len(ticks),'actual frame/action count mismatch')
  need(actual_physics_steps==240+6*n and np.array_equal(ticks,np.arange(n)) and np.allclose(ts,np.arange(n)/20.,rtol=0,atol=1e-8),'actual control clock mismatch')
  for a in (q,qd,actions,applied):need(a.shape==(n,12) and np.isfinite(a).all(),'invalid kernel 12D')
  need(state36.shape==(n,36) and np.isfinite(state36).all(),'invalid kernel 36D')
  need(np.allclose(q,np.stack([r['q'] for r in self.rows]),rtol=0,atol=2e-6) and np.allclose(qd,np.stack([r['qd'] for r in self.rows]),rtol=0,atol=2e-6),'RGB observed state does not match pre-action kernel state')
  need(np.allclose(applied,np.stack([r['write_target'] for r in self.rows]),rtol=0,atol=2e-6),'captured native write differs from kernel applied action')
  need(np.allclose(state36[:,:12],q,rtol=0,atol=1e-6) and np.allclose(state36[:,12:24],qd,rtol=0,atol=1e-6) and np.allclose(state36[:,24:],np.vstack([vector(res['reset_held_target_12'][0]),applied[:-1]]),rtol=0,atol=2e-6),'deployable causal previous-action contract')
  objects=np.asarray(res['rec_obj20'][0],dtype=np.float32);need(objects.shape==(n,21,13) and np.isfinite(objects).all() and np.allclose(objects,np.stack([r['objects_xyzw'] for r in self.rows]),rtol=0,atol=2e-6),'actual object state mismatch')
  need(np.allclose(actions,applied,rtol=0,atol=2e-6),'requested and applied differ; no unqualified demonstration labels')
  reset=vector(res['reset_held_target_12'][0]);phases=np.asarray(res['rec_phase'][0]);need(phases.shape==(n,) and phases.dtype.kind=='U','phase inventory')
  return {'objects_xyzw':objects,'object_names':np.asarray(DYN),'reset_held_target':reset,'final_applied_target':applied[-1].copy(),'phases':phases,'q':q,'qd':qd,'state36':state36,'requested_action':actions,'applied_action':applied,'tick_id':ticks,'timestamp_s':ts,'physics_step':np.asarray([r['physics_step'] for r in self.rows])}
 def finish(self,res,actual_physics_steps,certified,probe=None):
  a=self.validate(res,actual_physics_steps,certified)
  n=len(a['q']);need(set(self.writers)==set(CAMERAS),'camera inventory mismatch')
  if probe is None:probe=ffprobe_video
  videos={}
  for c in CAMERAS:
   w=self.writers[c];p=self.out/(c+'.mp4');need(w.closed and not w.is_stub and w.frame_count==n and p.is_file(),'camera writer not finalized '+c)
   q=probe(p);need(q['frames']==n and q['width']==480 and q['height']==480 and q['fps']==20.,'decoded camera grid mismatch '+c)
   videos[c]={**q,'sha256':sha(p)}
  path=self.out/'diagnostic_frames.npz';need(not path.exists(),'fresh diagnostic records')
  np.savez_compressed(path,**a)
  rgb_path=self.out/'diagnostic_rgb_samples.npz';need(not rgb_path.exists(),'fresh RGB stats source');np.savez_compressed(rgb_path,ticks=np.asarray(self.sample_ticks),**{c:np.stack(self.rgb_samples[c]) for c in CAMERAS})
  meta={'status':'PASS_THREE_CAMERA_CAUSAL_DIAGNOSTIC_ONLY','not_lerobot_dataset':True,'no_training_export':True,'rows':n,'camera_keys':list(CAMERAS),'rgb_observation_before_native_write':True,'state_and_applied_action_verified_against_guarded_kernel':True,'frames_sha256':sha(path),'rgb_samples_sha256':sha(rgb_path),'rgb_sample_ticks':self.sample_ticks,'objects_are_teacher_evaluation_only':True,'videos':videos,'raw_rgb_hashes':[r['rgb_sha256'] for r in self.rows]}
  with (self.out/'diagnostic_camera_receipt.json').open('x') as f:json.dump(meta,f,indent=2)
  return meta
def ffprobe_video(path):
 from fractions import Fraction
 p=subprocess.run(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,avg_frame_rate,nb_read_frames','-of','json',str(path)],check=True,capture_output=True,text=True,timeout=60)
 s=json.loads(p.stdout)['streams'];need(len(s)==1,'missing video stream')
 return {'frames':int(s[0]['nb_read_frames']),'width':int(s[0]['width']),'height':int(s[0]['height']),'fps':float(Fraction(s[0]['avg_frame_rate']))}
