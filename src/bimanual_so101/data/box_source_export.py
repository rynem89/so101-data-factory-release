"""Explicit one-source box export admission, not Stage2 or generic generation."""
from pathlib import Path
import re
import numpy as np
from .dataset_manifest import require, sha, strict_json, verify_generic_manifest

PROMPT="Both arms lift the open handled box together, place it on the green shelf without spilling any contents, release and return home."
CAMERAS=('overview','left_wrist','right_wrist')

def check_export(root,receipt_sha,owner_sha):
    """No dataset modifications or receipt synthesis. Pin and reprove actual source."""
    from bimanual_so101.factory.adapters import validate_lerobot_v3_source
    from bimanual_so101.data.clean100_manifest import audit_lerobot_dataset_causality
    import pyarrow.parquet as pq
    root=Path(root).absolute(); require(root.resolve()==root and root.is_dir(),'canonical real source export')
    rep=root/'source_export_receipt.json';require(rep.is_file() and not rep.is_symlink() and sha(rep)==receipt_sha,'trusted source export receipt digest')
    d=strict_json(rep); expected=d['files']; found={}
    for p in root.rglob('*'):
        require(not p.is_symlink() and p.resolve().is_relative_to(root),'source export symlink/escape')
        if p.is_dir():continue
        require(p.is_file(),'source export regular file')
        if p!=rep:found[p.relative_to(root).as_posix()]=sha(p)
    require(expected==found,'complete exact source export payload coverage')
    require(d['status']=='PASS_SOURCE_SPECIFIC_LEROBOT_V3_N1_ONLY' and d['dataset_frames']==843 and d['episode_count']==1 and d['source_not_generic_randomization'] is True and d['teacher_object_state_audit_only'] is True and d['no_training_run'] is True and d['action_label']=='actual_applied_absolute_12_rad','exact box export scope')
    a=root/'source_audit';o=strict_json(a/'owner.json');n=strict_json(a/'receipt.json');c=strict_json(a/'diagnostic_camera_receipt.json');post=strict_json(a/'source_reset_postwrite.json')
    require(d['source_owner_sha256']==expected['source_audit/owner.json']==owner_sha and d['source_native_sha256']==o['native_receipt_sha256']==expected['source_audit/receipt.json'] and d['source_owner_seal_sha256']==o['seal_sha'],'exact source owner/native linkage')
    require(o['status']=='pass' and o['exit_code']==0 and o['cleanup_completed'] is True and o['pgid_reaped'] is True and o['post_idle_verified'] is True and o['three_camera_causal_diagnostic'] is True,'actual native owner HOLD')
    require(n['status']=='PASS_THREE_CAMERA_CAUSAL_SOURCE_DIAGNOSTIC_ONLY' and n['native_score'] is True and n['not_certified_stage1'] is True and n['no_training_export'] is True and n['guard_fail']==[None] and n['failure'] is None and n['original_stock_mount_unchanged'] is True and n['centered_forward_depth_transfer'] is True and n['payload_independent_parts']==20 and n['source_box_start_m']==[0.,-.15,0.] and n['destination_shelf_top_m']==[0.,0.,.12] and n['lower_support_run']>=60 and len(n['release_events'])==4 and n['terminal_dwell_span_s']>=1.-1e-8 and all(n['evaluator'][x] for x in ('lifted','carried','released')),'native source physical provenance')
    require(n['controls_executed']==843 and n['actual_physics_steps']==o['actual_physics_steps']==5298 and len(n['trace'])==5058 and n['guard_metrics']['torque_checks']==n['guard_metrics']['closure_checks']==[5058],'actual native trace/controls')
    for f in ('source_reset_prewrite.json','source_reset_postwrite.json'):
        require(expected['source_audit/'+f]==o[f+'_sha256'],'source reset linkage')
    require(post['status']=='PASS_EXACT_DIRECT_NATIVE_RESET' and post['single_initialization_pass'] and post['no_poststart_state_writes'] and post['source_object_count']==21,'source reset qualification')
    require(o['camera_receipt_sha256']==n['camera_receipt_sha256']==expected['source_audit/diagnostic_camera_receipt.json'] and c['rows']==843 and c['camera_keys']==list(CAMERAS) and c['rgb_observation_before_native_write'] is True and c['state_and_applied_action_verified_against_guarded_kernel'] is True and c['objects_are_teacher_evaluation_only'] is True,'native camera provenance')
    for f,k in [('diagnostic_frames.npz','frames_sha256'),('diagnostic_rgb_samples.npz','rgb_samples_sha256')]:require(expected['source_audit/'+f]==c[k],'native arrays linkage')
    with np.load(a/'diagnostic_frames.npz',allow_pickle=False) as z:
        q=z['q'];qd=z['qd'];s=z['state36'];act=z['applied_action'];reset=z['reset_held_target'];req=z['requested_action']
        require(q.shape==qd.shape==act.shape==req.shape==(843,12) and s.shape==(843,36) and all(np.isfinite(x).all() for x in (q,qd,s,act,req,reset)),'actual finite q/qd/action')
        require(np.array_equal(z['physics_step'],240+6*np.arange(843)) and np.array_equal(z['tick_id'],np.arange(843)) and np.allclose(z['timestamp_s'],np.arange(843)/20,rtol=0,atol=1e-8),'native clock')
        require(np.allclose(s[:,:12],q,rtol=0,atol=1e-6) and np.allclose(s[:,12:24],qd,rtol=0,atol=1e-6) and np.allclose(s[:,24:],np.vstack([reset,act[:-1]]),rtol=0,atol=2e-6) and np.allclose(req,act,rtol=0,atol=2e-6) and np.array_equal(z['final_applied_target'],act[-1]),'native applied target causality')
    ds=root/'dataset';v=validate_lerobot_v3_source(ds,require_causal_36d=True,expected_resolution_hw=(480,480));ca=audit_lerobot_dataset_causality(ds)
    require(ca['schema_mode']=='state36_with_aux' and ca['state_36d_status']=='causal_verified' and ca['state_36d_audit']['informative_leak_rows']==0 and v['tasks_by_index']=={0:PROMPT} and v['info']['total_frames']==843 and v['info']['total_episodes']==1 and v['seed_check']['checked_count']==0,'source singleton causal metadata; no invented seed')
    t=pq.read_table(ds/'data/chunk-000/file-000.parquet')
    expected_cols={'observation.state','observation.state_deployable_36d','action','action.delta_norm_12','timestamp','frame_index','episode_index','index','task_index'}
    require(set(t.column_names)==expected_cols,'exact no privileged training columns')
    for k,x in [('observation.state',q),('action',act),('observation.state_deployable_36d',s),('action.delta_norm_12',act-q)]:
        require(np.array_equal(np.asarray(t[k].to_pylist(),dtype=np.float32),x),'native/export all-frame identity '+k)
    payload={k.removeprefix('dataset/'):w for k,w in found.items() if k.startswith('dataset/')}
    require({k:w for k,w in payload.items() if k!='export_summary.json'}==v['source_file_digests'],'native metadata actual byte coverage')
    for cam in CAMERAS:
        k=f'videos/observation.images.{cam}/chunk-000/file-000.mp4';quality=d['full_decoded_rgb_quality'][cam]
        require(payload[k]==c['videos'][cam]['sha256'] and quality['frames']==843 and quality['black_frames']==0 and quality['frozen_ge_1s'] is False and quality['max_pts_err_s']<=1e-8,'actual native camera/export lineage '+cam)
    stats=strict_json(ds/'meta/stats.json')
    for k,arr in [('observation.state',q),('action',act)]:
        x=arr.astype(np.float64);checks={'min':x.min(0),'max':x.max(0),'mean':x.mean(0),'std':x.std(0),'q01':np.quantile(x,.01,axis=0),'q99':np.quantile(x,.99,axis=0)}
        require(all(np.asarray(stats[k][n]).shape==(12,) and np.max(abs(np.asarray(stats[k][n])-val))<=1e-4 for n,val in checks.items()) and stats[k]['count']==[843],'source normalization stats '+k)
    require(sha(rep)==receipt_sha and all(sha(root/k)==w for k,w in found.items()),'source bytes changed')
    return {'schema':'box_explicit_source_singleton_cpu_v1','source_export_receipt_sha256':receipt_sha,'source_owner_sha256':owner_sha,'source_native_sha256':d['source_native_sha256'],'source_scope':'one adapted stock centered-forward higher shelf source; not generic Stage2 or benchmark','episode_bounds':[[0,843]],'frames':843,'task_rows':{PROMPT:843},'manifest':{'payload_files':len(payload),'all_file_sha256':payload},'state_36d_status':'causal_verified','seed_provenance':'explicit source identity, no seed assigned','training_run':False,'gpu_touched':False,'physical_stage1_certified':False},payload
