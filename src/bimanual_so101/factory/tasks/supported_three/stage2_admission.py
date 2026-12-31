"""Portable strict source-bound supported-three Stage2 gate.
All external paths/expected hashes are explicit; never distribute source receipts/assets.
"""
import json,hashlib,re
from pathlib import Path
from collections.abc import Mapping
from dataclasses import dataclass
import numpy as np
from .support_gate import GreenSupportGate,need
from .support_certificate import frame_restore
from bimanual_so101.factory.tasks.cooperative_stack_native import compute_phase2_tape_sha256
TASK='cooperative_stack_bimanual_supported_v0'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def exact_digest(s):return type(s) is str and re.fullmatch('[0-9a-f]{64}',s) is not None
def strict_json(p,expected_sha=None):
 def unique(items):
  d={}
  for k,v in items:
   need(k not in d,'duplicate JSON key');d[k]=v
  return d
 raw=Path(p).read_bytes()
 if expected_sha is not None:need(exact_digest(expected_sha) and hashlib.sha256(raw).hexdigest()==expected_sha,'JSON changed from reviewed exact SHA')
 return json.loads(raw,object_pairs_hook=unique,parse_constant=lambda x:(_ for _ in ()).throw(ValueError('nonfinite JSON')))
def file_path(p):
 need(isinstance(p,(str,Path)),"explicit file path required");x=Path(p).expanduser().absolute();need(x.is_file() and not x.is_symlink() and x==x.resolve(),'explicit regular file without alias/symlink');return x
def dir_path(p):
 need(isinstance(p,(str,Path)),"explicit directory path required");x=Path(p).expanduser().absolute();need(x.is_dir() and not x.is_symlink() and x==x.resolve(),'explicit directory without alias/symlink');return x
def relative_file(root,name):
 from bimanual_so101.core.paths import resolve_safe_manifest_path
 return file_path(resolve_safe_manifest_path(root,name,require_file=True))
def load_proof(path,expected_sha):
 p=file_path(path);need(exact_digest(expected_sha) and sha(p)==expected_sha,'external reviewed source proof SHA mismatch')
 d=strict_json(p,expected_sha)
 need(set(d)=={'schema','receipt','receipt_sha256','owner','owner_sha256','source_manifest','source_manifest_sha256','plan_bundle_dir','plan_bundle_manifest_sha256'} and d['schema']=='supported_three_source_proof_v1','exact explicit source proof schema')
 for k in ('receipt_sha256','owner_sha256','source_manifest_sha256','plan_bundle_manifest_sha256'):need(exact_digest(d[k]),'bad source proof SHA '+k)
 return {'path':str(p),'sha256':expected_sha}
def verify_source(receipt,owner,expected_receipt_sha,proof):
 need(isinstance(proof,Mapping) and set(proof)=={'path','sha256'},'explicit reviewed supported-three source proof required')
 load_proof(proof['path'],proof['sha256']);d=strict_json(proof['path'],proof['sha256'])
 rp=file_path(receipt);op=file_path(owner)
 need(rp==file_path(d['receipt']) and op==file_path(d['owner']) and rp.name=='stage1_cert_receipt.json' and op.name=='owner_receipt.json' and rp.parent.name=='stage1_cert' and op.parent==rp.parent.parent,'exact reviewed native receipt/owner locations')
 need(exact_digest(expected_receipt_sha) and sha(rp)==expected_receipt_sha==d['receipt_sha256'] and sha(op)==d['owner_sha256'],'exact reviewed receipt and owner byte hashes')
 manifest=file_path(d['source_manifest']);root=manifest.parent
 need(sha(manifest)==d['source_manifest_sha256'],'exact reviewed native source manifest SHA')
 md=strict_json(manifest,d['source_manifest_sha256']);files=md.get('files');need(isinstance(files,dict) and len(files)>0,'source manifest files missing')
 need(rp.is_relative_to(root) and op.is_relative_to(root),'native owner and source root divergence')
 from bimanual_so101.core.paths import validate_portable_manifest_keys
 validate_portable_manifest_keys(files.keys())
 for name,h in files.items():need(exact_digest(h) and sha(relative_file(root,name))==h,'sealed source or plan bytes changed: '+name)
 required={'scripts/run_two_stage_factory.py','src/bimanual_so101/data/batched_factory.py','src/bimanual_so101/factory/tasks/supported_three/native_boundary.py','src/bimanual_so101/factory/tasks/supported_three/support_certificate.py','src/bimanual_so101/factory/tasks/supported_three/support_gate.py','src/bimanual_so101/factory/tasks/supported_three/task.py','src/bimanual_so101/factory/profiles.py','src/bimanual_so101/sim/gpu_guard.py'}
 for folder in ('src','scripts','configs'):
  required.update(p.relative_to(root).as_posix() for p in (root/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.json','.yaml','.yml','.txt','.toml','.sh'))
 required.add('manifests/seed_splits.json')
 need(required<=set(files),'source manifest missing actual native implementation/configuration')
 plan_dir=dir_path(d['plan_bundle_dir']);need(plan_dir.is_relative_to(root),'plan outside reviewed native source manifest root')
 plan=relative_file(root,(plan_dir/'plan_job_manifest.json').relative_to(root).as_posix());pd=strict_json(plan)
 need(plan.relative_to(root).as_posix() in files and pd['bundle_manifest_sha256']==d['plan_bundle_manifest_sha256'],'reviewed plan manifest binding')
 for c in pd['cases']:
  for k in ('json_file','npz_file'):need((plan_dir/c[k]).relative_to(root).as_posix() in files,'unsealed plan file')
 from bimanual_so101.factory.stage_bridge import load_and_verify_plan_bundles
 r=strict_json(rp,d['receipt_sha256']);o=strict_json(op,d['owner_sha256']);v=r['provenance'];js=v['job_spec']
 need(r['receipt_schema_version']=='stage1_cert_receipt_v2' and r['stage']=='stage1_batched_cert' and v['task_id']==TASK and v['source']=='plan_bundle_bridge' and js==pd['job_spec'] and v['plan_bundle_manifest_sha256']==pd['bundle_manifest_sha256'] and v['job_spec_digest']==pd['job_spec_digest'],'native plan job identity')
 load_and_verify_plan_bundles(plan_dir,expected_task_id=TASK,expected_bundle_manifest_sha256=pd['bundle_manifest_sha256'],expected_profile_id=v['profile_id'],expected_num_cert_envs=js['num_cert_envs'],expected_num_render_envs=js['num_render_envs'],expected_renderer_variant='ovrtx_pathtraced',expected_resolution_hw=(480,480),expected_environment_profile='m16_hybrid_legacy_overhead_v1')
 need(v['scene_overrides']=={'green_spawn_side':'left'} and v['allow_sibling_continue_on_guard_failure'] is False and v['quota_tight'] is False and r['num_envs']==js['num_cert_envs'] and js['num_render_envs']==1 and js['category']=='randomized','exact native fail-closed randomized left, N1 render')
 need(r['attempted_count']==len(r['ledger'])==len(pd['seeds']) and sorted(x['seed'] for x in r['ledger'])==sorted(pd['seeds']) and all(x['category']=='randomized' for x in r['ledger']),'complete native source denominator')
 need(r['accepted_count']==len(r['certified_records']) and r['accepted_count']+r['rejected_count']==r['attempted_count'] and r['accepted_count']>0,'accepted-only source; no empty/incomplete export')
 need(o['status']=='pass' and o['mode']=='stage1_only' and o['artifacts']['stage1_receipt_sha256']==sha(rp),'native owner receipt binding')
 stage=o['stages']['stage1'];need(stage['status']=='pass' and stage['exit_code']==0 and stage['pgid_reaped'] is stage['cleanup_completed'] is stage['post_idle_verified'] is True and stage['owner_signal'] is None and stage['error'] is None and 0<stage['peak_vram_mib']<=stage['cap_vram_mib']<=16384 and stage['idle_vram_mib']<4096 and stage['after_vram_mib']<4096,'actual bounded native owner cleanup')
 for k in ('job_identity_digest','run_request_digest','effective_scene_digest','dual_asset_contract_digest'):need(o[k]==v[k],'owner provenance identity '+k)
 spec_path=file_path(o['artifacts']['stage1_worker_spec_path']);need(spec_path.parent==op.parent and sha(spec_path)==o['artifacts']['stage1_worker_spec_sha256'],'actual worker spec')
 w=strict_json(spec_path);need(dir_path(w['plan_bundle_dir'])==plan_dir and w['job_spec']==js and w['plan_bundle_manifest_sha256']==pd['bundle_manifest_sha256'] and w['source']=='plan_bundle_bridge' and w['task_id']==TASK and w['run_request_digest']==v['run_request_digest'],'native worker used exact reviewed plan')
 accepted={x['seed']:x for x in r['ledger'] if x['accepted'] is True};records={x['seed']:x for x in r['certified_records']}
 need(len(accepted)==len(records)==r['accepted_count'] and set(accepted)==set(records),'unique accepted record mapping')
 for x in r['ledger']:
  if x['accepted'] is not True:need(x['accepted'] is False and x['strict_passed'] is False and x['cert_npz_path'] is None and x['cert_npz_sha256'] is None,'rejected lane no labels')
 for rec in r['certified_records']:
  row=accepted[rec['seed']];need(rec['cert_npz_path']==row['cert_npz_path'] and rec['cert_npz_sha256']==row['cert_npz_sha256'] and file_path(rec['cert_npz_path']).parent==rp.parent,'actual accepted certificate bytes/path')
 return VerifiedSource(rp,op,d['receipt_sha256'],d['owner_sha256'],plan_dir,accepted,records)

@dataclass(frozen=True)
class VerifiedSource:
 receipt:Path;owner:Path;receipt_sha:str;owner_sha:str;plan_dir:Path;accepted:dict;records:dict
STRICT_FLAGS=('stage1_right_base_lifted','stage1_base_placed_settled','stage1_left_mid_prestaged','stage1_concurrent_motion','boundary1_base_settled','stage2_mid_stacked_settled','stage2_right_top_prestaged','stage2_concurrent_motion','boundary2_mid_settled','tower3_stacked_settled','tower3_home_settled')
def validate_native_row(rec,summary):
 n=rec['steps_executed']
 need(rec['accepted'] is rec['strict_passed'] is rec['relaxed_passed'] is True and rec['guard_failure'] is None and rec['row_guard_outcome']=='pass' and rec['contact_closure_verified'] is True and rec['torque_guard_substeps_checked']==rec['contact_closure_substeps_checked']==3*n and rec['reset_settle_substeps_observed']==12 and rec['dart_applied_ticks']==0,'native strict guards and complete reset/substep evidence')
 for k in ('strict_flags','relaxed_flags'):
  need(set(rec[k])==set(STRICT_FLAGS) and all(v is True for v in rec[k].values()),'all exact native strict/relaxed flags')
 need(summary['green_spawn_side']=='left' and summary['reset_verified'] is True and summary['camera_clearance_verified'] is True and summary['replan1_boundary_revalidated'] is summary['replan2_boundary_revalidated'] is True,'exact randomized left support and measured boundary conditions')
def verify_plan_prefix(a,seed,b1,plan_dir):
 stem=f'{TASK}_randomized_seed{seed}'
 j=json.loads((plan_dir/(stem+'.json')).read_text());sp=j['scene_params']
 with np.load(plan_dir/(stem+'.npz'),allow_pickle=False) as z:targets=z['joint_targets_12d']
 need(j['seed']==seed and sp['green_spawn_side']=='left' and b1==len(targets)==sp['stage1_ticks'] and np.array_equal(a['actions_12'][:b1],targets),'actual verified seed initial action tape')
 names=['BlueBaseBlock','RedCubeMid','GreenCubeTop'];need(a['object_names'].tolist()==names,'exact object order')
 initial=a['objects_20hz_xyzw'][0,:,:7].astype(float);expected=np.array([sp['objects_init_xyzw'][k] for k in names],dtype=float)
 dist=np.linalg.norm(initial[:,:3]-expected[:,:3],axis=1);quat=(initial[:,3:7]/np.linalg.norm(initial[:,3:7],axis=1,keepdims=True)*expected[:,3:7]).sum(axis=1)
 angle=np.degrees(2*np.arccos(np.clip(np.abs(quat),0.,1.)))
 need(np.isfinite(initial).all() and np.max(dist)<=.002 and np.max(angle)<=1.,'actual seed-specific pose within unchanged native reset limits')
 for k,i in (('replan1',b1),('replan2',int(a['replan2_boundary_tick']))):
  need(int(a[k+'_boundary_tick'])==i and np.allclose(a['q_20hz'][i],a[k+'_boundary_q_12'],atol=1e-5,rtol=0) and abs(float(a['timestamps'][i])-float(a[k+'_boundary_t_s']))<=1e-4 and np.allclose(a['objects_20hz_xyzw'][i,0],a[k+'_boundary_base_state_xyzw'],atol=1e-5,rtol=0),'actual measured first/third boundary parity')
  if k=='replan2':need(np.allclose(a['objects_20hz_xyzw'][i,1],a[k+'_boundary_mid_state_xyzw'],atol=1e-5,rtol=0),'actual measured middle cube parity')
def verify_record(rec,summary,context):
 need(isinstance(context,VerifiedSource),'no verified explicit native source context')
 need(sha(context.receipt)==context.receipt_sha and sha(context.owner)==context.owner_sha,'native source changed since full verification')
 seed=rec['seed'];n=rec['steps_executed']
 need(rec['task_id']==TASK and type(seed) is int and type(n) is int and 0<n<=2100 and rec['category']=='randomized' and rec['stage2_export_qualified'] is False,'strict certificate bounds')
 row=context.accepted.get(seed);record=context.records.get(seed)
 need(row is not None and record is not None and all(rec.get(k)==v for k,v in record.items()) and summary==row['evaluator_summary'],'exact actual accepted native record')
 p=file_path(rec['cert_npz_path']);need(p.parent==context.receipt.parent and p.name==f'randomized_seed{seed}_cert.npz' and sha(p)==rec['cert_npz_sha256'],'actual exact native accepted NPZ')
 rs,os_=context.receipt_sha,context.owner_sha;plan_dir=context.plan_dir
 validate_native_row(rec,summary)
 need(summary['task_id']==TASK and summary['terminal_phase']=='tower3_home_settled' and summary['support_actual_latch'] is True and summary['cross_side_handover_detected'] is False and summary['collision_violations']==0,'source task semantics')
 with np.load(p,allow_pickle=False) as a:
  need(a['supported_certificate_schema'].item()==rec['supported_certificate_schema']=='cooperative_stack_bimanual_supported_stage1_v1','distinct certificate')
  b1,bs,b2=rec['supported_boundaries'];need(all(type(x) is int for x in (b1,bs,b2)) and 0<b1<bs<b2<n and a['supported_support_boundary_tick'].item()==bs,'exact measured boundary')
  need(int(a['replan2_boundary_tick'])==b2 and summary['replan1_boundary_tick']==b1 and summary['replan2_boundary_tick']==b2,'actual first/third boundary identity')
  verify_plan_prefix(a,seed,b1,plan_dir)
  act=a['actions_12'];need(act.shape==(n,12) and np.isfinite(act).all(),'exact actions')
  need(np.array_equal(a['control_tick_ids'],np.arange(n)) and np.array_equal(act,a['applied_targets_12']) and np.array_equal(act,a['requested_actions_12']),'actual measured applied/requested action parity')
  need(np.array_equal(a['states_36'][:,:12],a['q_20hz']) and np.array_equal(a['states_36'][:,12:24],a['qd_20hz']) and np.array_equal(a['states_36'][1:,24:],a['applied_targets_12'][:-1]) and np.array_equal(a['states_36'][0,24:],a['reset_held_target_12']),'exact causal36 from actual prior held commands')
  for (i,j,k),digest in zip(((b1,bs,'supported_donor_actions_12_f64'),(bs,b2,'supported_receiver_actions_12_f64'),(b2,n,'supported_top_actions_12_f64')),rec['supported_suffix_hashes'],strict=True):
   x=a[k];need(x.dtype==np.float64 and x.shape==(j-i,12) and compute_phase2_tape_sha256(x)==digest and np.array_equal(x.astype(np.float32),act[i:j]),'exact measured suffix')
  frames=str(a['supported_support_frames_json'].item());meta=str(a['supported_support_meta_json'].item());need(hashlib.sha256(frames.encode()).hexdigest()==rec['supported_support_frames_sha256'] and hashlib.sha256(meta.encode()).hexdigest()==rec['supported_support_meta_sha256'],'support history SHA')
  m=json.loads(meta);need(m==summary['supported_transfer_replan'],'support summary')
  gate=GreenSupportGate()
  for row in json.loads(frames):gate.update(frame_restore(row),native_guard_ok=True)
  l=gate.latched;need(l is not None and tuple(m['pose_xyzw'])==l.pose_xyzw and m['actual_dwell_s']==l.dwell_s and 0<=m['t_s']-l.tick_s<=1/60+1e-6,'actual support dwell replay')
  need(np.allclose(a['q_20hz'][bs],m['q_12'],atol=1e-5,rtol=0) and np.allclose(a['objects_20hz_xyzw'][bs,2],m['current_green_state_xyzw'],atol=1e-5,rtol=0) and abs(float(a['timestamps'][bs])-m['t_s'])<=1e-4,'support boundary frame parity')
 return {'schema_version':'so101_supported_three_stage2_meta_v1','task_id':TASK,'seed':seed,'category':'randomized','source_cert_npz_sha256':rec['cert_npz_sha256'],'source_stage1_receipt_sha256':rs,'source_owner_sha256':os_,'supported_boundary_ticks':[b1,bs,b2],'support_dwell_s':float(l.dwell_s),'supported_suffix_hashes':list(rec['supported_suffix_hashes']),'qualification_status':'stage1_physical_only','stage2_export_qualified':False}
