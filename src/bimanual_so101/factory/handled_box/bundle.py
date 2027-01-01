"""Exact local source-specific fixture identity. No asset/data bytes bundled with source."""
from pathlib import Path
from dataclasses import dataclass
import hashlib,json,shutil
import numpy as np
from scipy.spatial.transform import Rotation
PHASES=('approach','descend','close','lift','carry','lower','release','retreat','home')
HOME=np.tile([0.,-1.58,1.46,1.1,0.,0.],2)
DYN=('Box',)+tuple('Nut'+str(i) for i in range(20))
STATIC=('Table','Shelf','PedestalL','PedestalR')
BOX_MASS=.046981635220125786
BODIES={'Box':BOX_MASS,**{n:.001408 for n in DYN[1:]}}
TOTAL_MG=sum(BODIES.values())*9.81
PINS={
 'Box.usda':'26b263f8612d815cfae1b97ee8e3b9423f95bf6322a0fb0aacd577098b0b0487',
 'Nut.usda':'26b3dcd4e65811b94de9c99127a01a418cb486b98cdf3dd22ff7854779235e04',
 'Shelf.usda':'c4175f2c6dd2e06cde5f34d360c8e88f66cce8d37d3deee7288cbae3f8047dc7',
 'asset_manifest.json':'62e261844a6639c35ffd89dd6d2c75d47904c1330b0ea196db6de8219db9f18d',
 'reset.json':'2e02abc6fa684b091aaca2f7138644b414261d2e3b5e02f08b5b4ea6cfd1cd4a',
 'plan.npz':'12636fe5b653120c1a0e7fce39d91732d78361729eafb9ff20b97d0faa337cac',
 'prior_native_receipt.json':'e4c12d7a4e758263870c15365cf7eabd016dca83f1b072d96483a616adb576e2',
 'prior_owner_receipt.json':'d77c6bc682d712a7eed3e592a008feeeb835f10e64a461ed75fabcf3f80fb93f',
 'prior_export_receipt.json':'e65963727afc2054e50eede46386706f5d31d838aa6b8dfd99cc2bdf6545336c',
 'prior_static_owner_receipt.json':'54d9a706a7acacb83d871bf079095619bfe4bc4553fab414de8685a7739ae788',
 'prior_static_sensor_receipt.json':'a555bdce6256d2d5a82920a9f918feba8c849611ff1fc5c954f1a84720bad831',
 'prior_static_worker_receipt.json':'ab8e875bf880e4dd4e64523960067b349fe3b9a863398af0376221885120ea27',
 'prior_static_window_receipt.json':'b9aad995311fa399405a3a169d8d511528a5bf1b0c4b704e5a56904ef1dac93a',
 'prior_static_layout_receipt.json':'dd91d3aac019db31883e7cbaf39ca7b271298f75220009e338dbb5fe79a30cbb',
}
MANIFEST={'schema':'handled_box_centered_forward_source_bundle_v3','source_commit':'5d69bbfb96677e5fd52b4fd60b5824c17de68ce6','source_not_exact_benchmark':True,'approved_visible_handle_adaptation':True,'centered_forward_depth_transfer':True,'files':PINS}
PINS_SANITIZED={
 **PINS,
 'prior_owner_receipt.json':'7cb9ceb384d6fa2effaa59117ce23059adaf243fe947823ef2d66617173d7cf8',
 'prior_export_receipt.json':'6a137105380f94d036557556a40d0655cefe3823024b7280af3f8dd7558e34f5',
 'prior_static_owner_receipt.json':'f75b43f53966dab05a52c01b94c2b09dbc74d107f5e9dadcd95aba262c9b8904',
}
MANIFEST_SANITIZED={**MANIFEST,'files':PINS_SANITIZED}
MARKS={'right_open_hold_end':49,'right_clear_hold_end':73,'left_open_hold_end':122,'left_clear_hold_end':152}
def need(ok,msg):
 if not ok:raise RuntimeError(msg)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
 return h.hexdigest()
@dataclass(frozen=True)
class SourceBundle:
 root:Path
 pins:dict=None
 def _pins(self):
  return self.pins if self.pins is not None else PINS
 def file(self,n):
  pins=self._pins()
  need(n in pins,'unknown source file');p=self.root/n
  need(p.is_file() and not p.is_symlink() and p.resolve().parent==self.root and sha(p)==pins[n],'source bundle file drift: '+n);return p
 @classmethod
 def load(cls,root):
  root=Path(root).resolve();p=root/'manifest.json'
  need(p.is_file() and not p.is_symlink(),'external source manifest mismatch')
  loaded=json.loads(p.read_text(encoding='utf-8'))
  if loaded==MANIFEST:
   pins=PINS
  elif loaded==MANIFEST_SANITIZED:
   pins=PINS_SANITIZED
  else:
   raise RuntimeError('external source manifest mismatch')
  s=cls(root,pins)
  for n in pins:s.file(n)
  s.state0();s.plan();s.verify_reference()
  return s
 def state0(self):
  d=json.loads(self.file('reset.json').read_text());need(d['source_derived_not_exact_benchmark'] and d['adapted_count']=={'nuts':20,'spheres':0} and d['zero_velocity_initial_reset_only'],'source reset scope')
  out={k:np.asarray(v,dtype=float) for k,v in d['objects_xyz_wxyz_v_omega'].items()}
  need(set(out)==set(DYN),'source dynamic inventory')
  for n,a in out.items():need(a.shape==(13,) and np.isfinite(a).all() and abs(np.linalg.norm(a[3:7])-1)<1e-5 and np.max(np.abs(a[7:]))==0,'source initial pose '+n)
  old=out['Box'].copy();old_rot=Rotation.from_quat(old[[4,5,6,3]])
  for a in out.values():
   a[:3]=np.array([0.,-.15,0.])+old_rot.inv().apply(a[:3]-old[:3]);a[3:7]=(old_rot.inv()*Rotation.from_quat(a[[4,5,6,3]])).as_quat()[[3,0,1,2]]
  return out
 def plan(self):
  with np.load(self.file('plan.npz'),allow_pickle=False) as z:q=z['q_targets_debug'];ph=z['phases'];obj=z['object_pose_debug']
  need(q.shape==(755,12) and obj.shape==(755,3) and np.isfinite(q).all() and np.isfinite(obj).all() and tuple(dict.fromkeys(ph))==PHASES,'exact source tape')
  need(np.max(np.abs(np.diff(np.vstack([HOME,q]),axis=0)))<=.020001,'source target step')
  tapes={n:q[ph==n].copy() for n in PHASES};need(len(tapes['release'])==152,'source staged release row count')
  bases=np.stack([np.diag([-1.,-1.,1.,1.])]*2);bases[:,0,3]=[-.18,.18];bases[:,1,3]=-.28;bases[:,2,3]=.12
  relative=np.stack([np.eye(4)]*2);relative[1,:2,:2]=[[-1,0],[0,-1]];relative[:,0,3]=[-.11312,.11312];relative[:,2,3]=.054
  return tapes,bases,relative
 def verify_reference(self):
  pins=self._pins()
  d=json.loads(self.file('prior_native_receipt.json').read_text());o=json.loads(self.file('prior_owner_receipt.json').read_text())
  need(d['native_score'] is True and d['status']=='PASS_THREE_CAMERA_CAUSAL_SOURCE_DIAGNOSTIC_ONLY' and d['three_camera_causal_diagnostic'] and d['centered_forward_depth_transfer'] and d['approved_handle_adaptation'] and d['not_exact_airseai_benchmark'] and d['not_certified_stage1'] and d['no_export'] and d['straddle_plan_sha256']==pins['plan.npz'] and d['approved_stock_higher_shelf_adaptation'] and d['original_stock_mount_unchanged'] and d['source_box_start_m']==[0.,-.15,0.] and d['destination_shelf_top_m']==[0.,0.,.12] and d['lower_support_run']>=60 and d['payload_independent_parts']==20 and abs(d['loaded_mass_kg']-sum(BODIES.values()))<1e-12,'prior native diagnostic scope')
  need(d['controls_executed']==843 and d['actual_physics_steps']==5298 and len(d['trace'])==5058 and d['actual_terminal_dwell_samples']==259 and d['terminal_dwell_span_s']>=2.15-1e-8 and d['evaluator']['lifted'] and d['evaluator']['carried'] and d['evaluator']['released'] and d['failure'] is None and d['guard_fail']==[None] and len(d['release_events'])==4,'prior diagnostic completion evidence')
  need(o['native_receipt_sha256']==pins['prior_native_receipt.json'] and o['native_score'] is True and o['cleanup_completed'] and o['pgid_reaped'] and o['post_idle_verified'],'prior owner proof')
  e=json.loads(self.file('prior_export_receipt.json').read_text());need(e['status']=='PASS_SOURCE_SPECIFIC_LEROBOT_V3_N1_ONLY' and e['episode_count']==1 and e['dataset_frames']==843 and e['source_native_sha256']==pins['prior_native_receipt.json'] and e['source_owner_sha256']==pins['prior_owner_receipt.json'] and all(x['frames']==843 and x['black_frames']==0 and not x['frozen_ge_1s'] and x['max_pts_err_s']==0. for x in e['full_decoded_rgb_quality'].values()),'prior actual standard export proof')
  v=json.loads(self.file('prior_static_owner_receipt.json').read_text());w=json.loads(self.file('prior_static_worker_receipt.json').read_text());c=json.loads(self.file('prior_static_sensor_receipt.json').read_text());p=json.loads(self.file('prior_static_window_receipt.json').read_text());l=json.loads(self.file('prior_static_layout_receipt.json').read_text());need(v['status']=='pass' and v['guard']['cleanup_completed'] and v['guard']['pgid_reaped'] and v['guard']['post_idle_verified'] and w['physics_steps_after_reset']==0 and w['no_demo_or_dataset'] and w['no_expert_actions'] and w['window_sha256']==pins['prior_static_window_receipt.json'] and w['sensor_sha256']==pins['prior_static_sensor_receipt.json'] and c['configured_layout_evidence_sha256']==p['configured_layout_evidence_sha256']==pins['prior_static_layout_receipt.json'] and c['native_reset_state_unchanged'] and c['no_physics_steps'] and len(c['rows'])==3 and len(l['actual_objects'])==22 and p['native_full_window_scene'] and not p['viewer_show_controls'],'prior actual static viewer proof')
  return {'prior_controls':843,'prior_physics_steps':5298,'prior_terminal_dwell_s':d['terminal_dwell_span_s'],'prior_three_cameras':True,'prior_standard_lerobot_rows':843,'prior_static_gui_verified':True,'source_box_start_m':[0.,-.15,0.],'destination_shelf_top_m':[0.,0.,.12],'original_stock_mount_unchanged':True,'not_dataset':True}
def prepare_bundle(out,inputs):
 out=Path(out).resolve();need(not out.exists(),'fresh external bundle output')
 need(set(inputs)==set(PINS),'exact external input inventory')
 for n,p in inputs.items():
  p=Path(p);need(p.is_file() and sha(p)==PINS[n],'wrong exact source input '+n)
 out.mkdir(parents=True)
 for n,p in inputs.items():shutil.copyfile(p,out/n)
 (out/'manifest.json').write_text(json.dumps(MANIFEST,indent=2))
 return SourceBundle.load(out)
