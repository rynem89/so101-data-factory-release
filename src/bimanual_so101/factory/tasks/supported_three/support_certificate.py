"""Distinct third-boundary certificate checks. Not registered in native exporter."""
from dataclasses import asdict
import numpy as np
from .support_gate import GreenSupportGate,need
from bimanual_so101.factory.task_evaluators import MultiObjectFrame
from bimanual_so101.factory.tasks.cooperative_stack_native import compute_phase2_tape_sha256
def frame_record(f):
 return {'t_s':float(f.t_s),'objects':{k:np.asarray(v).tolist() for k,v in f.objects.items()},'object_pad_forces':{k:np.asarray(v).tolist() for k,v in f.object_pad_forces.items()},'pair_forces':[[a,b,float(v)] for (a,b),v in sorted(f.pair_forces.items())],'contacts':[list(v) for v in f.contacts],**{k:np.asarray(getattr(f,k)).tolist() for k in ('q','qd','target','effort','gravity','tcp','desired_tcp','wrist','wrist_cam_clearance_m')}}
def frame_restore(d):
 return MultiObjectFrame(t_s=d['t_s'],objects={k:np.asarray(v) for k,v in d['objects'].items()},object_pad_forces={k:np.asarray(v) for k,v in d['object_pad_forces'].items()},pair_forces={(a,b):v for a,b,v in d['pair_forces']},contacts=tuple(tuple(v) for v in d['contacts']),**{k:np.asarray(d[k]) for k in ('q','qd','target','effort','gravity','tcp','desired_tcp','wrist','wrist_cam_clearance_m')})
def validate_three_boundaries(ev,actions,*,synthetic_fixture=False):
 """Actual caller must run original native safety and full physical validation separately.
 Replays support frame semantics, verifies three immutable suffixes; not source authenticity by itself.
 """
 need(ev.phase2_replan_info and ev.support_replan_info and ev.phase3_replan_info,'missing actual replan receipt')
 p,s,q=ev.phase2_replan_info,ev.support_replan_info,ev.phase3_replan_info
 b1=p['replan_boundary_tick'];bs=s['boundary_tick'];b2=q['replan_boundary_tick']
 a=np.asarray(actions);need(a.ndim==2 and a.shape[1]==12 and np.isfinite(a).all() and len(a)<=2100,'action tape bounds')
 need(0<b1<bs<b2<len(a),'strict three boundary order')
 for lo,hi,rep,tape in ((b1,bs,p,ev.phase2_tape_12d_f64),(bs,b2,s,ev.support_tape),(b2,len(a),q,ev.phase3_tape_12d_f64)):
  need(tape.dtype==np.float64 and tape.shape==(hi-lo,12) and rep['phase_ticks']==hi-lo and compute_phase2_tape_sha256(tape)==rep['phase_motion_sha256'],'exact three suffix clocks/digest')
  need(np.array_equal(a[lo:hi].astype(np.float32),tape.astype(np.float32)),'actual commanded suffix mismatch')
 gate=GreenSupportGate()
 for row in ev.support_frames:gate.update(frame_restore(row),native_guard_ok=True)
 need(gate.latched is not None and gate.latched==ev.support_source,'actual support semantics replay mismatch')
 need(s['actual_dwell_s']+1e-9>=.5 and 0<=s['t_s']-gate.latched.tick_s<=1/60+1e-6,'stale support snapshot')
 return {'schema':'supported_three_cube_boundary_receipt_cpu_v1','control_steps':len(a),'boundaries':[b1,bs,b2],'support_frames':len(ev.support_frames),'suffixes_verified':3,'synthetic_fixture':bool(synthetic_fixture),'physical_success':None,'native_export_qualified':False}

def native_certificate_fields(ev,npz_kwargs,steps_exec):
 """Called ONLY after actual native evaluator.success and native outer guards.
 Keeps old certificate untouched and records explicit third boundary.
 """
 import json,hashlib
 need(ev.success and ev.failure is None and len(npz_kwargs['actions_12'])==steps_exec,'native task not complete')
 proof=validate_three_boundaries(ev,npz_kwargs['actions_12'])
 b1,bs,b2=proof['boundaries'];s=ev.support_replan_info
 q=np.asarray(npz_kwargs['q_20hz']);ob=np.asarray(npz_kwargs['objects_20hz_xyzw']);ts=np.asarray(npz_kwargs['timestamps'])
 need(list(npz_kwargs['object_names'])==['BlueBaseBlock','RedCubeMid','GreenCubeTop'],'exact certified object order')
 need(np.allclose(q[bs],s['q_12'],atol=1e-5,rtol=0) and np.allclose(ob[bs,2],s['current_green_state_xyzw'],atol=1e-5,rtol=0) and abs(float(ts[bs])-s['t_s'])<=1e-4,'native recorded support boundary snapshot mismatch')
 out={}
 for k,snap,idx in (('replan1',ev.replan1_boundary_snapshot,b1),('replan2',ev.replan2_boundary_snapshot,b2)):
  need(np.allclose(q[idx],snap['q_12'],atol=1e-5,rtol=0) and abs(float(ts[idx])-float(snap['t_s']))<=1e-4,'native boundary q/time mismatch')
  need(np.allclose(ob[idx,0],snap['base_state_xyzw'],atol=1e-5,rtol=0),'native boundary base mismatch')
  if k=='replan2':need(np.allclose(ob[idx,1],snap['mid_state_xyzw'],atol=1e-5,rtol=0),'native boundary mid mismatch')
  out[k+'_boundary_tick']=np.asarray(idx,dtype=np.int64)
  for name,value in snap.items():out[k+'_boundary_'+name]=np.asarray(value,dtype=np.float64)
 frames=json.dumps(ev.support_frames,sort_keys=True,separators=(',',':'),allow_nan=False);meta=json.dumps(s,sort_keys=True,separators=(',',':'),allow_nan=False)
 out.update(supported_certificate_schema=np.asarray('cooperative_stack_bimanual_supported_stage1_v1'),supported_support_boundary_tick=np.asarray(bs,dtype=np.int64),supported_support_boundary_q_12=np.asarray(s['q_12'],dtype=np.float64),supported_support_boundary_green_state_xyzw=np.asarray(s['current_green_state_xyzw'],dtype=np.float64),supported_support_meta_json=np.asarray(meta),supported_support_frames_json=np.asarray(frames),supported_donor_actions_12_f64=ev.phase2_tape_12d_f64,supported_receiver_actions_12_f64=ev.support_tape,supported_top_actions_12_f64=ev.phase3_tape_12d_f64)
 return out,{'task_id':'cooperative_stack_bimanual_supported_v0','supported_certificate_schema':'cooperative_stack_bimanual_supported_stage1_v1','supported_boundaries':[b1,bs,b2],'supported_support_frames_sha256':hashlib.sha256(frames.encode()).hexdigest(),'supported_support_meta_sha256':hashlib.sha256(meta.encode()).hexdigest(),'supported_suffix_hashes':[compute_phase2_tape_sha256(x) for x in (ev.phase2_tape_12d_f64,ev.support_tape,ev.phase3_tape_12d_f64)],'stage2_export_qualified':False}
