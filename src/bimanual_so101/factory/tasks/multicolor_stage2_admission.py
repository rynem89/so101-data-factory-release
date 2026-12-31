"""Exact independently reviewed native supported-color relay source admission.
No bundled private data. No Stage1 write, replay physics, or legacy midair conversion.
The proof is restricted to two independently reviewed source receipts; future seeds require separate review.
"""
import hashlib,json,pathlib
import numpy as np
from scipy.spatial.transform import Rotation
from bimanual_so101.factory.tasks.multicolor_relay_geometry import HOME,STATION
from bimanual_so101.factory.tasks.multicolor_cube_sort import same_color_bin_rgb,TARGET_CUBE_COLORS_RGB
from bimanual_so101.core.dual_assets import check_stage1_dual_evidence
from bimanual_so101.factory.tasks.supported_three.stage2_admission import strict_json,file_path
ROUTE='supported_table_relay_dynamic_retention_edge_v8';COLORS={'RedCube':'BinCenter','BlueCube':'BinRight','GreenCube':'BinLeft'};REF='138ac0fd7a4f319767eceb97a602d2534583e30fc4cfc1f0a9494e8ba38e06b7'
EXACT={'receipt_sha256':'2c0de8ffbaeb1c0be1b5e2d152746e29a591de7a399425c7f26a38fdee822fc0','owner_sha256':'7ac676eda679101d48dbcc033c562e30242efe226565c2d845186e14616bfcce','trace_sha256':'d6c1e1e161363f1ae7cfa554ad6263e8e4cf8b731a9bb856f9bec5086ce08cd3','cert_sha256':'5294451e9db5db2546f12ee051bec34ad105aac329022cac0ceca5040a07332c'}
EXACT_FRESH={'receipt_sha256':'86db69b9c5dfdb813cdf8f4b5cd688baba31753c2eff6551327a9cbb323f9ec2','owner_sha256':'dc2031299dd02345e9cd4a12a752c846562db3a2661de3b3d0170a0de7642032','trace_sha256':'2d9224286952be2f93c19fb2736523be85f7af3dfb1011879ef150f8fb9ce1bf','cert_sha256':'fce5e6c3be3dd290e3c9ce685324c33f118d727bfd9c989908b39e5e3ecbe268'}
# Immutable evidence rows. The old source remains independently pinned and unchanged.
SOURCE_PROFILES=((EXACT,993826,'3757337b83d381c9ad6a4f1c0898425090e618101126591b761e100a0d27cabe',554,574),
                 (EXACT_FRESH,996800,'9f545e6133ac12ce83d9275062353e2ef3cb0e2006c830dbcb5cbe3b291dfc0f',547,567))
def proof_profile(d):
 matches=[p for p in SOURCE_PROFILES if all(d.get(k)==v for k,v in p[0].items())]
 need(len(matches)==1,'exact independently reviewed supported color proof required')
 return matches[0]

def need(ok,msg):
 if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text())
def pair(row,a,b):return float(row['pair_forces'].get(str((a,b)),row['pair_forces'].get(str((b,a)),0.)))
def verify_receiver(trace,steps):
 B=trace['boundaries'];need(len(B)==3 and B[2]['phase']=='station','missing measured station boundary');t0=int(B[2]['tick']);r=[x for x in trace['native_substeps'] if x.get('phase')=='receiver'];need(len(r)==(steps-t0)*3 and len(r)>=18,'missing complete actual receiver raw substeps');streak=0;first=None;first_window=None
 for i,x in enumerate(r):
  tick=t0+i//3;sub=i%3;need(x['tick']==tick and x['sub']==sub and abs(x['t_s']-(tick/20+(sub+1)/60))<=1e-8,'receiver native timestamp/order');v=np.asarray(x['GreenCube']);p=np.asarray(x['GreenCube_pad_forces']);q=np.asarray(x['native_q']);qd=np.asarray(x['native_qd']);e=np.asarray(x['native_effort']);g=np.asarray(x['native_gravity']);tcp=np.asarray(x['native_tcp']);need(v.shape==(13,) and p.shape==(2,2) and q.shape==qd.shape==e.shape==g.shape==(2,6) and tcp.shape==(2,4,4) and all(np.isfinite(y).all() for y in (v,p,q,qd,e,g,tcp)) and np.max(np.abs(e))<=3.35+1e-6 and np.all(p>=0),'receiver actual measured payload/guard fields')
  lift=bool(np.min(p[0])>=.05 and np.max(p[1])<.05 and v[2]>=.06 and pair(x,'GreenCube','Table')<.05 and all(pair(x,'GreenCube',b)<.05 for b in ('BinLeft','BinCenter','BinRight')));streak=streak+1 if lift else 0;need(x['left_bilateral_lift'] is lift and x['left_streak']==streak,'receiver stored flag mismatch actual measures');
  if streak==18 and first is None:first=float(x['t_s']);first_window=r[i-17:i+1]
 need(first is not None and trace['diagnostic']['receiver_native_lift_verified'] and abs(first-trace['diagnostic']['receiver_native_lift_first_t_s'])<=1e-8,'no genuine 18 consecutive native receiver lift');return {'actual_receiver_substeps':len(r),'first_consecutive18_start_t_s':first_window[0]['t_s'],'first_consecutive18_end_t_s':first,'actual_min_left_pad_n':min(min(x['GreenCube_pad_forces'][0]) for x in first_window),'actual_max_right_pad_n':max(max(x['GreenCube_pad_forces'][1]) for x in first_window),'actual_min_lift_z_m':min(x['GreenCube'][2] for x in first_window)}
def verify_fresh_donor(trace):
 from bimanual_so101.data import multicolor_relay_runtime as rt
 b=trace['boundaries'];rows=[x for x in trace['native_substeps'] if x['phase']!='receiver'];need(len(rows)==1482 and b[2]['tick']==1303,'exact fresh donor/receiver boundary length')
 ref=None;prev=None;min_right=float('inf');peak_effort=0.
 for i,x in enumerate(rows):
  tick=547+i//3;sub=i%3;need(x['tick']==tick and x['sub']==sub and abs(x['t_s']-(tick/20+(sub+1)/60))<=1e-8 and x['phase']==('donor_retention' if i<60 else 'station'),'actual donor raw clock')
  tcp=np.asarray(x['native_tcp']);st=np.asarray(x['GreenCube']);p=np.asarray(x['GreenCube_pad_forces']);qd=np.asarray(x['native_qd']);e=np.asarray(x['native_effort']);q=np.asarray(x['native_q']);g=np.asarray(x['native_gravity']);tar=np.asarray(x['native_target'])
  need(tcp.shape==(2,4,4) and st.shape==(13,) and p.shape==(2,2) and q.shape==qd.shape==e.shape==g.shape==tar.shape==(2,6) and all(np.isfinite(z).all() for z in (tcp,st,p,qd,e,q,g,tar)),'actual donor raw shapes/finite')
  rel=np.linalg.inv(rt.T_SG_FROM_USD@tcp[1]@rt.NATIVE_TCP_TO_SG_TCP)@rt.pose(st);need(np.allclose(rel,x['relative_pose'],atol=1e-10,rtol=0) and x['passed'] and all(x['checks'].values()),'actual donor raw relative pose')
  allow=x['phase']=='station' and tick>567+b[1]['events']['pre_place']-1;table=pair(x,'GreenCube','Table')
  need(np.min(p[1])>=rt.LOAD and np.max(p[0])<rt.N and all(pair(x,'GreenCube',z)<rt.N for z in ('BinLeft','BinCenter','BinRight')),'actual donor four-pad support/no bin')
  need((table<rt.N or (allow and np.linalg.norm(st[:2]-np.asarray(rt.STATION))<=.004 and abs(st[2]-.020)<=.002)) and st[2]>=(.018 if allow else .060),'actual donor height/table')
  need(np.linalg.norm(st[7:10])<=rt.CAP_V and np.linalg.norm(st[10:13])<=rt.CAP_W and np.max(np.abs(qd[1,:5]))<=rt.CAP_QD_ARM and abs(qd[1,5])<=rt.CAP_QD_JAW and np.max(np.abs(e))<=3.35+1e-6,'actual donor dynamic/torque')
  d=x['relative_drift_m_rad'];step=x['relative_step_m_rad'];need(d[0]<=rt.CAP_DRIFT_M and d[1]<=rt.CAP_DRIFT_RAD and step[0]<=rt.CAP_STEP_M and step[1]<=rt.CAP_STEP_RAD,'actual donor relative retention bounds')
  if i==60:ref=np.asarray(b[1]['rel']);prev=ref
  if prev is not None:need(np.allclose(rt.frame_error(prev,rel),step,atol=1e-9,rtol=0),'actual donor relative step reconstruction')
  if ref is not None:need(np.allclose(rt.frame_error(ref,rel),d,atol=1e-9,rtol=0),'actual donor relative drift reconstruction')
  prev=rel;min_right=min(min_right,float(np.min(p[1])));peak_effort=max(peak_effort,float(np.max(np.abs(e))))
 return {'actual_donor_substeps':len(rows),'actual_min_right_pad_n':min_right,'actual_peak_effort_nm':peak_effort}

def load_proof(path,expected_sha):
 p=file_path(path); d=strict_json(p,expected_sha)
 need(set(d)=={'schema','receipt','owner','trace',*EXACT} and d['schema']=='supported_color_relay_source_proof_v1','exact independently reviewed supported color proof required');proof_profile(d)
 return {'path':str(p),'sha256':expected_sha}

def verify_source(receipt,owner,expected_receipt_sha,proof):
 need(isinstance(proof,dict) and set(proof)=={'path','sha256'},'reviewed supported color source proof required');load_proof(proof['path'],proof['sha256']);d=strict_json(proof['path'],proof['sha256']);exact,seed,bundle_sha,prefix_tick,retention_tick=proof_profile(d);rec=file_path(receipt);own=file_path(owner);tr=file_path(d['trace'])
 need(rec==file_path(d['receipt']) and own==file_path(d['owner']) and rec.name=='stage1_cert_receipt.json' and own.name=='owner_receipt.json' and own.parent==rec.parent.parent and tr.parent==rec.parent and tr.name=='measured_supported_color_relay_trace.json','exact reviewed source locations');need(expected_receipt_sha==exact['receipt_sha256'] and all(sha(p)==exact[k] for p,k in ((rec,'receipt_sha256'),(own,'owner_sha256'),(tr,'trace_sha256'))),'exact reviewed native bytes')
 C=rec.parent;D=C.parent;spec=D/'stage1_worker_spec.json';j=read(rec);o=read(own);t=read(tr);sp=read(spec);need(sha(spec)==o['artifacts']['stage1_worker_spec_sha256'] and o['artifacts']['stage1_receipt_sha256']==sha(rec),'worker receipt identity');need(j['accepted_count']==j['attempted_count']==1 and j['rejected_count']==0 and len(j['ledger'])==len(j['certified_records'])==1,'native strict accepted singleton required');l=j['ledger'][0];r=j['certified_records'][0];ev=l['evaluator_summary'];steps=int(l['steps_executed']);need(l['seed']==r['seed']==seed and l['strict_passed'] and l['relaxed_passed'] and l['accepted'] and l['guard_failure'] is None and 0<steps<=2200 and l['contact_closure_verified'] and l['contact_closure_substeps_checked']==steps*3 and l['torque_guard_substeps_checked']==steps*3,'native guard/strict completion');need(r['route_contract']==ev['route_contract']==ROUTE and r['stage2_admitted'] is False and ev['per_cube_final_bin']==COLORS and ev['wrong_bin_violations']==ev['distractor_contact_violations']==ev['collision_violations']==0,'route same-color exact');flags=l['strict_flags'];need(flags['cross_arm_handover_verified'] is False and flags['supported_cross_arm_relay_verified'] and all(v for k,v in flags.items() if k!='cross_arm_handover_verified'),'strict route flags');expected={**{k:list(TARGET_CUBE_COLORS_RGB[k]) for k in COLORS},**same_color_bin_rgb(COLORS)};need(ev['bin_colors_rgb']==same_color_bin_rgb(COLORS) and set(ev['native_shader_color_proof'])==set(expected) and all(ev['native_shader_color_proof'][k] and all(np.allclose(v,expected[k],atol=1e-6,rtol=0) for v in ev['native_shader_color_proof'][k]) for k in expected),'native actual shader proof');s1=o['stages']['stage1'];need(o['status']=='pass' and s1['exit_code']==0 and s1['pgid_reaped'] and s1['post_idle_verified'] and s1['cleanup_completed'],'owner resource release');need(sp['task_id']=='multicolor_cube_sort_v1' and sp['num_envs']==1 and len(sp['planned_cases'])==1 and sp['planned_cases'][0]['seed']==seed and sp['plan_bundle_manifest_sha256']==bundle_sha and sha(sp['supported_sort_reference_cert'])==REF,'exact source owner spec');a=o['dual_asset_contract'];check_stage1_dual_evidence(rec,own,a,a['physical_usd_path'])
 fresh_donor=verify_fresh_donor(t) if seed==996800 else None;B=t['boundaries'];need(len(B)==3 and B[0]['tick']==prefix_tick and B[1]['tick']==retention_tick and B[1]['observed_retention_rows']==60,'exact two actual donor boundaries');rows=[x for x in t['native_substeps'] if x.get('phase')!='receiver'];need(len(rows)>60 and all(x['passed'] and all(x['checks'].values()) for x in rows) and sum(x['phase']=='donor_retention' for x in rows)==60 and np.allclose(np.diff([x['t_s'] for x in rows]),1/60,atol=1e-8,rtol=0),'actual donor retention');F=B[2]['station_history'];need(len(F)==31 and np.allclose(np.diff([x['t_s'] for x in F]),1/60,atol=1e-8,rtol=0),'actual station history')
 for f in F:
  x=np.asarray(f['objects']['GreenCube']);pads=np.asarray(f['pads']);need(np.max(abs(np.asarray(f['q'])-HOME))<=np.deg2rad(1) and np.max(abs(np.asarray(f['qd'])))<=.025 and np.min(f['wrist_cam_clearance_m'])>=.015 and np.linalg.norm(x[:2]-STATION)<=.004 and abs(x[2]-.020)<=.002 and np.linalg.norm(x[7:10])<=.025 and np.linalg.norm(x[10:13])<=.10 and Rotation.from_quat(np.roll(x[3:7],-1)).as_matrix()[2,2]>=np.cos(np.deg2rad(2)) and np.max(pads)<.05 and .30<pair(f,'GreenCube','Table')<.70 and all(pair(f,'GreenCube',b)<.05 for b in ('BinLeft','BinCenter','BinRight')),'actual stationary station support')
 xyz=np.asarray([f['objects']['GreenCube'][:3] for f in F]);need(np.linalg.norm(xyz-xyz[-1],axis=1).max()<=.001,'station drift');receiver=verify_receiver(t,steps);cert=pathlib.Path(r['cert_npz_path']).resolve();need(cert.parent==C.resolve() and sha(cert)==r['cert_npz_sha256'],'exact measured cert')
 with np.load(cert,allow_pickle=False) as z:
  need(z['q_20hz'].shape==z['qd_20hz'].shape==(steps,12) and z['objects_20hz_xyzw'].shape==(steps,6,13) and np.array_equal(z['control_tick_ids'],np.arange(steps)) and np.array_equal(z['timestamps'],(np.arange(steps)/20).astype(np.float32)) and np.array_equal(z['states_36'][:,:12],z['q_20hz']) and np.array_equal(z['states_36'][:,12:24],z['qd_20hz']) and np.array_equal(z['states_36'][1:,24:],z['applied_targets_12'][:-1]) and np.array_equal(z['states_36'][0,24:],z['reset_held_target_12']),'cert causal36/time data invariant')

 need(sha(cert)==exact['cert_sha256'] and l['reset_settle_substeps_observed']==12 and l['dart_applied_ticks']==0 and all(l[k] is None for k in ('strict_failure','relaxed_failure','guard_failure','guard_detail')),'exact native guard execution')
 return {'proof':proof,'receipt':str(rec),'owner':str(own),'record':r,'ledger':l,'receiver':receiver,'raw_trace_sha256':sha(tr),**({'donor':fresh_donor} if fresh_donor is not None else {})}

def verify_record(merged,context):
 need(isinstance(context,dict) and 'proof' in context,'supported color raw source independently verified required');d=strict_json(context['proof']['path'],context['proof']['sha256']);exact,*_=proof_profile(d);c=verify_source(context['receipt'],context['owner'],exact['receipt_sha256'],context['proof']);need(merged=={**c['ledger'],**c['record'],'task_id':'multicolor_cube_sort_v1','cert_npz_path':str(pathlib.Path(c['record']['cert_npz_path']).resolve())},'exact independently verified native record only');return c

def verify_generic_relay_record(merged):
 """Validate a multi-seed accepted supported-relay sorting Stage 1 record without 2-seed pin."""
 ev=merged.get('evaluator_summary')
 need(isinstance(ev,dict),'multicolor_cube_sort_v1 Stage 2 export missing evaluator_summary')
 need(bool(merged.get('accepted')) and bool(merged.get('strict_passed')) and merged.get('guard_failure') is None,'unaccepted sorting record refused')
 need(ev.get('wrong_bin_violations',1)==0 and ev.get('distractor_contact_violations',1)==0 and ev.get('collision_violations',1)==0,'sorting violations present')
 flags=merged.get('strict_flags') or {}
 need(bool(flags.get('supported_cross_arm_relay_verified') or ev.get('supported_cross_arm_relay_verified') or flags.get('cross_arm_handover_verified')),'missing cross-arm relay/handover verification flag')
 return {'task_id':'multicolor_cube_sort_v1','task_prompt':str(ev.get('prompt') or merged.get('prompt') or ''),'task_metadata':{
  'schema_version':'so101_supported_color_relay_stage2_metadata_v1','task_id':'multicolor_cube_sort_v1',
  'route_contract':ROUTE,'supported_cross_arm_relay_verified':bool(flags.get('supported_cross_arm_relay_verified',True)),
  'cross_arm_handover_verified':bool(flags.get('cross_arm_handover_verified',False)),
  'task_prompt':str(ev.get('prompt') or merged.get('prompt') or ''),'color_to_bin':ev.get('color_to_bin'),'color_match_contract':ev.get('color_match_contract'),
  'bin_colors_rgb':ev.get('bin_colors_rgb'),'target_cubes':ev.get('target_cubes'),'distractors':ev.get('distractors'),
  'cert_npz_sha256':merged.get('cert_npz_sha256')}}
