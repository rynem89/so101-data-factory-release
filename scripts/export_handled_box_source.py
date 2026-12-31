#!/usr/bin/env python3
"""CPU-only exact successful source capture to standard LeRobotV3; no physics or replay."""
import argparse,json,os,shutil
from pathlib import Path
import numpy as np
from bimanual_so101.factory.handled_box.bundle import need,sha,PINS,DYN,SourceBundle
from bimanual_so101.factory.handled_box.recording import CAMERAS,ffprobe_video
from run_handled_box_source import code_sha
PROMPT='Both arms lift the open handled box together, move it straight forward onto the centered green shelf without spilling any contents, release and return home.'
def admit(capture,owner,owner_sha):
 capture=Path(capture).resolve();owner=Path(owner).resolve();need(sha(owner)==owner_sha,'exact external owner digest');o=json.loads(owner.read_text());need(o['status']=='pass' and o['exit_code']==0 and o['cleanup_completed'] and o['pgid_reaped'] and o['post_idle_verified'] and o['code_sha256']==code_sha() and o['plan_sha256']==PINS['plan.npz'],'native owner or code HOLD')
 need(Path(o['capture_path']).resolve()==capture and owner==capture.with_suffix('.owner.json'),'owner capture path mismatch')
 argv=o['argv'];need(argv[2]==str(Path(__file__).with_name('run_handled_box_source.py').resolve()) and argv[argv.index('--out')+1]==str(capture) and argv[argv.index('--code-sha')+1]==code_sha() and '--child' in argv and '--explicit-go' in argv,'exact owner argv mismatch')
 sb=SourceBundle.load(Path(o['source_path']));need(argv[argv.index('--source')+1]==str(sb.root) and sha(sb.root/'manifest.json')==o['source_manifest_sha256'],'exact owner source mismatch')
 p=capture/'receipt.json';need(sha(p)==o['native_receipt_sha256'],'actual physical receipt mismatch');d=json.loads(p.read_text());seed_i=int(d.get('seed',0))
 start_ok=(d['source_box_start_m']==[0.,-.15,0.]) if seed_i==0 else (len(d['source_box_start_m'])==3 and abs(d['source_box_start_m'][0])<=.015 and abs(d['source_box_start_m'][1]+.15)<=.015 and abs(d['source_box_start_m'][2])<=.001)
 need(d['status']=='PASS_THREE_CAMERA_CAUSAL_SOURCE_DIAGNOSTIC_ONLY' and d['native_score'] and d['three_camera_causal_diagnostic'] and d['not_certified_stage1'] and d['no_training_export'] and d['guard_fail']==[None] and d['failure'] is None and d['source_bundle_plan_sha256']==PINS['plan.npz'] and d['source_reference_native_receipt_sha256']==PINS['prior_native_receipt.json'] and d['approved_stock_higher_shelf_adaptation'] and d['original_stock_mount_unchanged'] and d['centered_forward_depth_transfer'] and start_ok and d['destination_shelf_top_m']==[0.,0.,.12] and d['lower_support_run']>=60 and len(d['release_events'])==4 and d['actual_terminal_dwell_samples']>=121 and d['terminal_dwell_span_s']>=1.-1e-8 and all(d['evaluator'][x] for x in ('lifted','carried','released')),'physical and source certificate HOLD')
 n=d['controls_executed'];need(d['actual_physics_steps']==240+6*n and len(d['trace'])==6*n and d['guard_metrics']['torque_checks']==[6*n] and d['guard_metrics']['closure_checks']==[6*n] and len(d['initial_object_pose_readback'])==21 and len(d['root_pose_readback'])==2,'actual full control/reset proof')
 for f,k in [('source_reset_prewrite.json','reset_prewrite_sha256'),('source_reset_postwrite.json','reset_postwrite_sha256')]:need(sha(capture/f)==o[k],'source reset audit drift')
 post=json.loads((capture/'source_reset_postwrite.json').read_text());need(post['status']=='PASS_EXACT_DIRECT_NATIVE_RESET' and post['single_initialization_pass'] and post['no_poststart_state_writes'] and post['source_object_count']==21,'native reset evidence HOLD')
 p=capture/'diagnostic_camera_receipt.json';need(sha(p)==d['camera_receipt_sha256'],'camera certificate drift');m=json.loads(p.read_text());need(m['rows']==n and m['camera_keys']==list(CAMERAS) and m['rgb_observation_before_native_write'] and m['state_and_applied_action_verified_against_guarded_kernel'] and m['objects_are_teacher_evaluation_only'],'causal camera HOLD')
 for f,k in [('diagnostic_frames.npz','frames_sha256'),('diagnostic_rgb_samples.npz','rgb_samples_sha256')]:need(sha(capture/f)==m[k],'causal artifact drift '+f)
 with np.load(capture/'diagnostic_frames.npz',allow_pickle=False) as z:a={k:z[k] for k in z.files}
 with np.load(capture/'diagnostic_rgb_samples.npz',allow_pickle=False) as z:r={k:z[k] for k in z.files}
 need(a['q'].shape==(n,12) and a['qd'].shape==(n,12) and a['state36'].shape==(n,36) and a['objects_xyzw'].shape==(n,21,13) and tuple(a['object_names'])==DYN,'native array dimensions')
 need(all(np.isfinite(a[k]).all() for k in ('q','qd','state36','objects_xyzw','requested_action','applied_action','timestamp_s','reset_held_target','final_applied_target')),'nonfinite actual data')
 need(np.array_equal(a['physics_step'],240+6*np.arange(n)) and np.array_equal(a['tick_id'],np.arange(n)) and np.allclose(a['timestamp_s'],np.arange(n)/20,rtol=0,atol=1e-8),'native data clock')
 need(np.allclose(a['state36'][:,:12],a['q'],rtol=0,atol=1e-6) and np.allclose(a['state36'][:,12:24],a['qd'],rtol=0,atol=1e-6) and np.allclose(a['state36'][:,24:],np.vstack([a['reset_held_target'],a['applied_action'][:-1]]),rtol=0,atol=2e-6) and np.allclose(a['requested_action'],a['applied_action'],rtol=0,atol=2e-6) and np.array_equal(a['final_applied_target'],a['applied_action'][-1]),'causal action HOLD')
 need(np.allclose(np.asarray(d['last_measured']['held']).reshape(12),a['final_applied_target'],rtol=0,atol=2e-6),'final native held target drift')
 import hashlib
 ticks=np.arange(0,n,20);need(np.array_equal(r['ticks'],ticks) and m['rgb_sample_ticks']==ticks.tolist(),'RGB sample clock')
 for c in CAMERAS:
  v=capture/(c+'.mp4');need(sha(v)==m['videos'][c]['sha256'] and ffprobe_video(v)=={k:m['videos'][c][k] for k in ('frames','fps','width','height')},'native video drift '+c)
  need(r[c].shape==(len(ticks),480,480,3) and r[c].dtype==np.uint8,'actual RGB sample dimensions')
  need(all(hashlib.sha256(fr.tobytes()).hexdigest()==m['raw_rgb_hashes'][int(i)][c] for i,fr in zip(ticks,r[c])),'actual raw RGB sample digest')
 return a,r,d,m

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--capture',type=Path,required=True);p.add_argument('--owner',type=Path);p.add_argument('--owner-sha');p.add_argument('--out',type=Path,required=True);p.add_argument('--explicit-go',action='store_true');a=p.parse_args();need(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and a.explicit_go,'explicit CPU conversion only');need(not a.out.exists(),'fresh output')
 from bimanual_so101.data.lerobot_v3_exporter import write_unified_lerobot_v3_from_streamed_episodes,validate_lerobot_v3_layout
 from bimanual_so101.factory.quality_report import scan_decoded_rgb
 import pyarrow.parquet as pq
 cap=a.capture.resolve()
 cohort_file=cap/'box_cohort_receipt.json'
 if cohort_file.is_file():
  cohort=json.loads(cohort_file.read_text())
  accepted_eps=[e for e in cohort['episodes'] if e['status']=='pass']
  need(len(accepted_eps)>0,'no accepted episodes in box cohort')
  eps=[];rgb_samples={c:[] for c in CAMERAS};total_rows=0;first_admit=None
  for ep_i,entry in enumerate(accepted_eps):
   ep_dir=Path(entry['capture_dir']);ep_own=Path(entry['owner_path']);ep_sha=entry['owner_sha256']
   x,r,d,m=admit(ep_dir,ep_own,ep_sha)
   if first_admit is None:first_admit=(x,d,m)
   eps.append({'episode_index':ep_i,'accepted':True,'task_prompt':PROMPT,'states_12':x['q'],'states_36':x['state36'],'actions_12':x['applied_action'],'actions_delta_12':x['applied_action']-x['q'],'video_paths':{c:ep_dir/(c+'.mp4') for c in CAMERAS}})
   for c in CAMERAS:rgb_samples[c].append(r[c])
   total_rows+=len(x['q'])
  root=a.out/'dataset'
  summary=write_unified_lerobot_v3_from_streamed_episodes(root,eps,fps=20,task_prompt=PROMPT,camera_keys=CAMERAS,image_hw=(480,480),rgb_samples_per_cam=rgb_samples,video_backends=('ffmpeg',),category_tag='handled_box_cohort',require_accepted=True)
  layout=validate_lerobot_v3_layout(root);need(layout.get('valid',layout.get('ok',False)),'LeRobot native layout check HOLD: '+str(layout))
  t=pq.read_table(root/'data/chunk-000/file-000.parquet');need(t.num_rows==total_rows and not any('object' in k for k in t.column_names),'standard parquet cohort readback')
  payload_hashes={p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*')) if p.is_file()}
  (a.out/'sha256_manifest.json').write_text(json.dumps(payload_hashes,indent=2,sort_keys=True))
  (a.out/'dataset_manifest.json').write_text(json.dumps({'task_id':'handled_loaded_box_source_v1','total_episodes':len(eps),'total_frames':total_rows,'quality_checks':{'sha256_count':len(payload_hashes)}},indent=2))
  (a.out/'stage2_causal_36d_receipt.json').write_text(json.dumps({'ok':True,'task_id':'handled_loaded_box_source_v1','episodes':len(eps),'total_frames':total_rows},indent=2))
  rec={'status':'PASS_BOX_COHORT_LEROBOT_V3','task_id':'handled_loaded_box_source_v1','dataset_frames':total_rows,'episode_count':len(eps),'schema':'lerobot_v3.0','source_code_sha256':code_sha(),'cohort_receipt_sha256':sha(cohort_file),'layout':layout,'export_summary':summary}
  with (a.out/'source_export_receipt.json').open('x') as f:json.dump(rec,f,indent=2,allow_nan=False)
  print(json.dumps(rec));return
 owner=a.owner if a.owner is not None else cap.with_suffix('.owner.json')
 owner_sha=a.owner_sha if a.owner_sha is not None else sha(owner)
 x,r,d,m=admit(cap,owner,owner_sha)
 ep={'episode_index':0,'accepted':True,'task_prompt':PROMPT,'states_12':x['q'],'states_36':x['state36'],'actions_12':x['applied_action'],'actions_delta_12':x['applied_action']-x['q'],'video_paths':{c:cap/(c+'.mp4') for c in CAMERAS}}
 root=a.out/'dataset';summary=write_unified_lerobot_v3_from_streamed_episodes(root,[ep],fps=20,task_prompt=PROMPT,camera_keys=CAMERAS,image_hw=(480,480),rgb_samples_per_cam={c:[r[c]] for c in CAMERAS},video_backends=('ffmpeg',),category_tag='handled_box_centered_forward_source_n1',require_accepted=True)
 layout=validate_lerobot_v3_layout(root);need(layout.get('valid',layout.get('ok',False)),'LeRobot native layout check HOLD: '+str(layout))
 t=pq.read_table(root/'data/chunk-000/file-000.parquet');need(t.num_rows==len(x['q']) and np.array_equal(np.asarray(t['action'].to_pylist(),dtype=np.float32),x['applied_action']) and np.array_equal(np.asarray(t['observation.state_deployable_36d'].to_pylist(),dtype=np.float32),x['state36']) and np.array_equal(np.asarray(t['observation.state'].to_pylist(),dtype=np.float32),x['q']) and not any('object' in k for k in t.column_names),'standard parquet actual readback')
 quality={}
 for c in CAMERAS:
  v=root/'videos'/('observation.images.'+c)/'chunk-000/file-000.mp4';need(sha(v)==m['videos'][c]['sha256'],'copied video bytes drift '+c)
  quality[c]=scan_decoded_rgb(v,480,480,len(x['q']),20);need(quality[c]['black_frames']==0 and not quality[c]['frozen_ge_1s'],'full decoded camera quality HOLD '+c)
 audit=a.out/'source_audit';audit.mkdir();
 for f in ('receipt.json','diagnostic_camera_receipt.json','diagnostic_frames.npz','diagnostic_rgb_samples.npz','source_reset_prewrite.json','source_reset_postwrite.json'):shutil.copyfile(cap/f,audit/f)
 shutil.copyfile(owner,audit/'owner.json')
 payload_hashes={p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*')) if p.is_file()}
 (a.out/'sha256_manifest.json').write_text(json.dumps(payload_hashes,indent=2,sort_keys=True))
 (a.out/'dataset_manifest.json').write_text(json.dumps({'task_id':'handled_loaded_box_source_v1','total_episodes':1,'total_frames':len(x['q']),'quality_checks':{'sha256_count':len(payload_hashes)}},indent=2))
 (a.out/'stage2_causal_36d_receipt.json').write_text(json.dumps({'ok':True,'task_id':'handled_loaded_box_source_v1','episodes':1,'total_frames':len(x['q'])},indent=2))
 files={p.relative_to(a.out).as_posix():sha(p) for p in sorted(a.out.rglob('*')) if p.is_file()};rec={'status':'PASS_SOURCE_SPECIFIC_LEROBOT_V3_N1_ONLY','task_id':'handled_loaded_box_source_v1','dataset_frames':len(x['q']),'episode_count':1,'schema':'lerobot_v3.0','source_owner_sha256':owner_sha,'source_native_sha256':sha(cap/'receipt.json'),'source_code_sha256':code_sha(),'source_not_generic_randomization':int(d.get('seed',0))==0,'no_training_run':True,'teacher_object_state_audit_only':True,'action_label':'actual_applied_absolute_12_rad','files':files,'layout':layout,'full_decoded_rgb_quality':quality,'export_summary':summary}
 with (a.out/'source_export_receipt.json').open('x') as f:json.dump(rec,f,indent=2,allow_nan=False)
 print(json.dumps(rec))
if __name__=='__main__':main()
