"""Independent offline Stage1 supported-three evidence verifier; no Stage2 approval."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from bimanual_so101.factory.tasks.supported_three.support_gate import GreenSupportGate,need
from bimanual_so101.factory.tasks.supported_three.support_certificate import frame_restore
from bimanual_so101.factory.tasks.cooperative_stack_native import compute_phase2_tape_sha256
TASK='cooperative_stack_bimanual_supported_v0'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify(root):
 root=Path(root);owner=json.loads((root/'owner_receipt.json').read_text());rpath=root/'stage1_cert/stage1_cert_receipt.json';r=json.loads(rpath.read_text())
 need(owner['status']=='pass' and owner['mode']=='stage1_only' and owner['artifacts']['stage1_receipt_sha256']==sha(rpath),'owner Stage1 proof')
 need(r['provenance']['task_id']==TASK and r['provenance']['plan_bundle_manifest_sha256']=='1c8df866ab690542c3a72a26e52ceff154c2b7d93056d36d80ea306e525b8420' and r['num_envs']==1 and r['attempted_count']==r['accepted_count']==1 and r['rejected_count']==0,'exact one accepted known repair seed')
 row,=r['ledger'];rec,=r['certified_records'];n=row['steps_executed']
 need(row['seed']==rec['seed']==991051 and row['accepted'] is row['strict_passed'] is row['relaxed_passed'] is True and row['guard_failure'] is None and row['row_guard_outcome']=='pass' and row['contact_closure_verified'] is True and row['contact_closure_substeps_checked']>=3*n and row['torque_guard_substeps_checked']>=3*n and all(row['strict_flags'].values()) and n<=2100,'native safety/strict evidence')
 e=row['evaluator_summary'];need(e['task_id']==TASK and e['terminal_phase']=='tower3_home_settled' and e['support_actual_latch'] is True and e['cross_side_handover_detected'] is False,'distinct supported transfer terminal')
 p=Path(rec['cert_npz_path']);need(p.resolve().parent==(root/'stage1_cert').resolve() and sha(p)==rec['cert_npz_sha256']==row['cert_npz_sha256'],'actual immutable NPZ')
 with np.load(p,allow_pickle=False) as a:
  need(a['supported_certificate_schema'].item()==rec['supported_certificate_schema']=='cooperative_stack_bimanual_supported_stage1_v1' and rec['stage2_export_qualified'] is False,'distinct schema')
  b1,bs,b2=rec['supported_boundaries'];need(0<b1<bs<b2<n and a['supported_support_boundary_tick'].item()==bs,'boundary order')
  act=a['actions_12'];need(act.shape==(n,12) and np.isfinite(act).all(),'actual action tape')
  for (i,j,k),digest in zip(((b1,bs,'supported_donor_actions_12_f64'),(bs,b2,'supported_receiver_actions_12_f64'),(b2,n,'supported_top_actions_12_f64')),rec['supported_suffix_hashes']):
   x=a[k];need(x.dtype==np.float64 and x.shape==(j-i,12) and compute_phase2_tape_sha256(x)==digest and np.array_equal(x.astype(np.float32),act[i:j]),'suffix digest/actual actions')
  frames=str(a['supported_support_frames_json'].item());meta=str(a['supported_support_meta_json'].item());need(hashlib.sha256(frames.encode()).hexdigest()==rec['supported_support_frames_sha256'] and hashlib.sha256(meta.encode()).hexdigest()==rec['supported_support_meta_sha256'],'support history identity')
  m=json.loads(meta);need(m==e['supported_transfer_replan'],'summary support metadata')
  gate=GreenSupportGate()
  for row_f in json.loads(frames):gate.update(frame_restore(row_f),native_guard_ok=True)
  l=gate.latched;need(l is not None and tuple(m['pose_xyzw'])==l.pose_xyzw and m['actual_dwell_s']==l.dwell_s and 0<=m['t_s']-l.tick_s<=1/60+1e-6,'replayed actual support history')
  need(np.allclose(a['q_20hz'][bs],m['q_12'],atol=1e-5,rtol=0) and np.allclose(a['objects_20hz_xyzw'][bs,2],m['current_green_state_xyzw'],atol=1e-5,rtol=0) and abs(float(a['timestamps'][bs])-m['t_s'])<=1e-4,'support physical frame parity')
 return {'status':'PASS_SUPPORTED_STAGE1_NATIVE_ONLY','seed':991051,'controls':n,'boundaries':[b1,bs,b2],'certificate_sha256':sha(p),'owner_sha256':sha(root/'owner_receipt.json'),'receipt_sha256':sha(rpath),'stage2_export_qualified':False}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();print(json.dumps(verify(a.root),indent=2))
