"""Generic exact factory payload admission. Canonical Clean100 pins stay separate."""
from __future__ import annotations
import hashlib,json,re
from pathlib import Path,PurePosixPath
from collections import Counter
import numpy as np


def require(ok,msg):
    if not ok:raise ValueError(msg)


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def strict_json(path):
    def pairs(rows):
        d={}
        for k,v in rows:
            require(k not in d,f'duplicate JSON key {k!r}');d[k]=v
        return d
    return json.loads(Path(path).read_text(),object_pairs_hook=pairs,parse_constant=lambda x:(_ for _ in ()).throw(ValueError(f'nonfinite JSON {x}')))


def load_dataset_manifest(manifest,expected_sha256):
    p=Path(manifest);require(p.is_file() and not p.is_symlink(),'manifest must be regular file');require(isinstance(expected_sha256,str) and re.fullmatch(r'[0-9a-f]{64}',expected_sha256) and sha(p)==expected_sha256,'trusted manifest digest mismatch')
    obj=strict_json(p);require(isinstance(obj,dict) and bool(obj),'nonempty payload manifest')
    for k,v in obj.items():
        rel=PurePosixPath(k);require(k==rel.as_posix() and not rel.is_absolute() and '..' not in rel.parts and '.' not in rel.parts and '\\' not in k and k not in ('','.') and all(ord(c)>=32 and ord(c)!=127 for c in k) and isinstance(v,str) and re.fullmatch(r'[0-9a-f]{64}',v),f'invalid manifest entry {k!r}')
    return obj


def verify_generic_manifest(dataset,manifest,expected_sha256):
    root=Path(dataset).absolute();require(root.is_dir() and root.resolve()==root and not root.is_symlink(),'dataset directory must be real canonical local path')
    expected=load_dataset_manifest(manifest,expected_sha256);found={}
    for f in root.rglob('*'):
        require(not f.is_symlink() and f.resolve().is_relative_to(root),f'symlink or escaped dataset member {f.relative_to(root)}')
        if f.is_dir():continue
        require(f.is_file(),f'nonregular dataset member {f.relative_to(root)}');found[f.relative_to(root).as_posix()]=sha(f)
    # Existing Stage2 exporter writes its nonpolicy summary separately and does not include it in payload manifest.
    # Bind those bytes in freeze; no arbitrary extra metadata or ignored payload.
    extra=set(found)-set(expected);require(extra<= {'export_summary.json'},f'unmanifested dataset files {sorted(extra)}')
    require(set(expected)<=set(found),f'missing manifest files {sorted(set(expected)-set(found))}')
    require(all(found[k]==v for k,v in expected.items()),'dataset SHA256 payload mismatch')
    return {'manifest_sha256':expected_sha256,'payload_files':len(expected),'all_file_sha256':dict(sorted(found.items())),'separately_bound_export_summary_sha256':found.get('export_summary.json')}


def verify_stage2_receipt_binding(sm,cr,cah,m):
    quality=sm['quality_checks']
    require(quality['stage2_causal_36d_receipt_sha256']==cah and quality['sha256_count']==m['payload_files'] and quality['causal_36d_verified'] is True and quality['ffprobe_verified'] is True and quality['ffprobe_mismatches']==0,'source Stage2 quality/causal receipt binding')
    expected={k:v for k,v in m['all_file_sha256'].items() if k!='export_summary.json' and not k.startswith('videos/')}
    require(bool(expected) and cr['export_file_sha256']==expected,'exact nonvideo causal receipt file binding')


def freeze_factory_dataset(dataset,manifest,expected_sha256):
    """Full exact data+video+causal source audit with actual task index and episode membership."""
    from bimanual_so101.factory.adapters import validate_lerobot_v3_source
    from bimanual_so101.data.clean100_manifest import audit_lerobot_dataset_causality
    import pyarrow.parquet as pq
    root=Path(dataset).absolute();m=verify_generic_manifest(root,manifest,expected_sha256)
    v=validate_lerobot_v3_source(root,require_causal_36d=True,expected_resolution_hw=(480,480))
    a=audit_lerobot_dataset_causality(root);require(a['schema_mode'] in ('causal12_only','state36_with_aux'),'partial auxiliary schema');require(a['schema_mode']=='causal12_only' or a['state_36d_status']=='causal_verified','noncausal auxiliary 36D')
    require(a['contract_action_representation']=='absolute_q_target_rad','absolute target contract')
    info=v['info'];task_by_index=v['tasks_by_index'];labels={};bounds=[];cursor=0;row_tasks=[]
    for ep,ts,ti,state,action in v['episodes']:
        require(np.isfinite(state).all() and np.isfinite(action).all(),'nonfinite numeric rows'); unique=np.unique(ti);require(len(unique)==1,'task changes within episode');idx=int(unique[0]);name=task_by_index[idx];require(v['ep_rows'][ep].get('tasks')==[name],'episode/task metadata mismatch');bounds.append([cursor,cursor+len(state)]);cursor+=len(state);row_tasks.extend([name]*len(state));labels[name]=labels.get(name,0)+len(state)
    require(cursor==info['total_frames'] and len(bounds)==info['total_episodes'] and len(labels)==len(task_by_index)==info['total_tasks'],'dataset/task counts')
    require(v['seed_check']['ok'] and v['seed_check']['checked_count']==len(bounds),'missing complete disjoint factory source seed provenance')
    source_meta=root.parent/'dataset_manifest.json';causal=root.parent/'stage2_causal_36d_receipt.json'
    require(source_meta.is_file() and not source_meta.is_symlink() and causal.is_file() and not causal.is_symlink(),'missing real Stage2 source/causal receipts')
    smh=sha(source_meta);cah=sha(causal);sm=strict_json(source_meta);cr=strict_json(causal)
    require(sm['total_frames']==cursor and sm['total_episodes']==len(bounds) and cr['ok'] is True and cr['checked_episodes']==len(bounds) and cr['total_rows_checked']==cursor and cr['first_row_mismatch_count']==cr['intra_episode_mismatch_count']==cr['informative_leak_rows']==0,'source applied-target causal receipt mismatch')
    require(a['schema_mode']=='state36_with_aux','fresh factory export must have original causal36 audit; exact causal12 derivatives use separate reference path')
    verify_stage2_receipt_binding(sm,cr,cah,m)
    prov=sm['episode_provenance'];require(len(prov)==len(bounds) and sorted(x['episode_index'] for x in prov)==list(range(len(bounds))),'source provenance row identities')
    for x in prov:
        i=x['episode_index'];lo,hi=bounds[i];require(type(x['seed']) is int and x['steps_executed']==hi-lo,'source episode seed/duration mismatch')
        if 'task_prompt' in x:require(x['task_prompt']==row_tasks[lo],'source prompt mismatch')
    require(sha(source_meta)==smh and sha(causal)==cah,'source receipt changed during audit')
    # Actual Stage2 data normalization: independent float64 recompute of numeric q01/q99, mean, std, min, max, count.
    stats=strict_json(root/'meta/stats.json');stat_report={}
    for k,ix in [('observation.state',3),('action',4)]:
        x=np.concatenate([e[ix] for e in v['episodes']],axis=0).astype(np.float64);s=stats[k];expected={'min':x.min(0),'max':x.max(0),'mean':x.mean(0),'std':x.std(0),'q01':np.quantile(x,.01,axis=0),'q99':np.quantile(x,.99,axis=0)};errors={}
        for n,arr in expected.items():
            got=np.asarray(s[n],dtype=float);require(got.shape==(12,) and np.isfinite(got).all(),f'invalid {k}/{n}');errors[n]=float(np.max(abs(got-arr)));require(errors[n]<=1e-4,f'stats mismatch {k}/{n}: {errors[n]}')
        require(np.asarray(s['count']).reshape(-1).tolist()==[len(x)],f'stat count {k}');stat_report[k]=errors
    # No change since verification; also binds the independent actual validator file inventory.
    require({k:w for k,w in m['all_file_sha256'].items() if k!='export_summary.json'}==v['source_file_digests'] and m['all_file_sha256']==verify_generic_manifest(root,manifest,expected_sha256)['all_file_sha256'],'source mutated during audit')
    return {'schema':'factory_generic_dataset_freeze_v1','manifest':m,'source_manifest_sha256':v['source_manifest_sha256'],'factory_stage2_manifest_sha256':smh,'factory_causal_36d_receipt_sha256':cah,'normalization_stats_sha256':sha(root/'meta/stats.json'),'task_rows':dict(sorted(labels.items())),'episode_bounds':bounds,'row_task_sha256':hashlib.sha256(json.dumps(row_tasks,ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),'seed_check':v['seed_check'],'schema_mode':a['schema_mode'],'state_36d_status':a['state_36d_status'],'numeric_stats_max_abs_errors':stat_report,'episodes':len(bounds),'frames':cursor,'fps':20,'cameras_resolution_hw':[480,480],'policy_input_keys':['observation.images.overview','observation.images.left_wrist','observation.images.right_wrist','observation.state'],'policy_output_keys':['action'],'actual_video_hash_count':len(v['video_sha256s']),'physical_qualification':False},row_tasks
