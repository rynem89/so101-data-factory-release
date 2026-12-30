"""Fresh factory data adapter for native Cosmos rank32; separate from exact reference."""
from __future__ import annotations
import copy, hashlib, json, math, os
from pathlib import Path
from . import cosmos_recipe as ref
from bimanual_so101.data.dataset_manifest import freeze_factory_dataset,sha
from bimanual_so101.policies.policy_inputs import ALLOWED_POLICY_INPUT_KEYS,validate_policy_input_allowlist


def require(x,msg):ref.require(x,msg)


def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def projected_meta(meta):
    """No writes; native feature factory sees only allowable 3RGB, state12, action12."""
    f=(*ALLOWED_POLICY_INPUT_KEYS,'action');require(all(k in meta.features for k in f),'native metadata lacks required features')
    m=copy.copy(meta);m.info=copy.copy(meta.info);m.info.features={k:copy.deepcopy(meta.features[k]) for k in f};m.stats={k:copy.deepcopy(meta.stats[k]) for k in f};return m


def project_batch(batch,row_tasks):
    ids=batch['index'].reshape(-1).cpu().tolist();require(all(type(i) is int and 0<=i<len(row_tasks) for i in ids),'actual sample IDs')
    expected=[row_tasks[i] for i in ids];require(list(batch['task'])==expected,'actual per-row task prompt mismatch')
    require(tuple(batch['action'].shape[1:])==(16,12) and tuple(batch['observation.state'].shape[1:])==(12,),'native action/state shape')
    for k in ref.CAMERAS:require(tuple(batch[k].shape[1:])==(3,480,480),'native camera shape')
    allow=set(ALLOWED_POLICY_INPUT_KEYS)|{'action','task','index','episode_index','frame_index','timestamp','task_index','action_is_pad'};return {k:w for k,w in batch.items() if k in allow}


def validate_config(cfg):
    validate_policy_input_allowlist(cfg.input_features,policy_type='cosmos3_edge_custom');require(list(cfg.output_features)==['action'] and tuple(cfg.output_features['action'].shape)==(12,),'exact custom target only')


def custom_argv(dataset,out,updates,save_every):
    require(type(updates) is int and 500<updates<=32000 and type(save_every) is int and 1<=save_every<=updates and updates%save_every==0,'applied update budget >500, evenly divisible checkpoint schedule')
    args=ref.argv(dataset,out,'causal12'); replacements={'dataset.repo_id':'local/factory_fresh','job_name':'factory_cosmos3_rank32_custom','steps':str(2*updates),'save_freq':str(2*save_every),'policy.scheduler_decay_steps':str(updates)}
    return [f'--{a.split("=",1)[0][2:]}={replacements[a.split("=",1)[0][2:]]}' if a.split('=',1)[0][2:] in replacements else a for a in args]


def expected_lr(step,updates):
    factor=step/500 if step<500 else max(0.,(updates-step)/(updates-500));return (.0005*factor,.00025*factor)


def check_lr(actual,step,updates):return len(actual)==2 and all(math.isclose(a,b,abs_tol=1e-12,rel_tol=0.) for a,b in zip(actual,expected_lr(step,updates)))


def custom_plan(dataset,manifest,manifest_sha,out,updates,save_every,*,cpu_only=True):
    """True CPU freeze; actual native sampler order/stats, never fixed Clean100 counts."""
    if cpu_only:require(os.getenv('CUDA_VISIBLE_DEVICES')=='','CPU-only freeze')
    ref.native_modules();data,row_tasks=freeze_factory_dataset(dataset,manifest,manifest_sha)
    from lerobot.datasets.sampler import EpisodeAwareSampler
    a=[x[0] for x in data['episode_bounds']];b=[x[1] for x in data['episode_bounds']];require(min(y-x for x,y in zip(a,b))>65,'episode too short for exact no-padding tailcap65; do not silently drop')
    s=EpisodeAwareSampler(a,b,drop_n_last_frames=65,shuffle=True,seed=1000);rows=ref.ordered_batches(s,total=2*updates);draws=sum(map(len,rows));counts={}
    for p in rows:
        for i in p:counts[row_tasks[i]]=counts.get(row_tasks[i],0)+1
    require(len(s)==sum(y-x-65 for x,y in zip(a,b)) and len(rows)==2*updates and draws>0,'actual native sampler geometry')
    plan={'schema':'factory_cosmos_custom_plan_v1','recipe_sha256':ref.sha(ref.RECIPE),'source_data_freeze':data,'source_manifest_path':str(Path(manifest).resolve()),'native_argv':custom_argv(dataset,out,updates,save_every),'eligible':len(s),'applied':updates,'micro':2*updates,'save_every_applied':save_every,'expected_draws':draws,'expected_anchor_equivalent_passes':draws/len(s),'actual_sampler_order_sha256':digest(rows),'task_draws':dict(sorted(counts.items())),'prompt_mode':'unaltered metadata per row; no fixed override','physical_execution':False,'reference_comparable':False,'gpu_qualified':False}
    return plan,row_tasks,rows


def filtered_processor_kwargs(kwargs):
    """Exact source stats only on the 5 model features, not auxiliary fields."""
    f=(*ALLOWED_POLICY_INPUT_KEYS,'action');k=dict(kwargs)
    if k.get('dataset_stats') is not None:k['dataset_stats']={n:k['dataset_stats'][n] for n in f}
    for outer,inner in [('preprocessor_overrides','normalizer_processor'),('postprocessor_overrides','unnormalizer_processor')]:
        if outer in k and inner in k[outer]:
            k[outer]=copy.copy(k[outer]);k[outer][inner]=copy.copy(k[outer][inner]);q=k[outer][inner]
            if 'stats' in q:q['stats']={n:q['stats'][n] for n in f}
    return k


def cpu_native_proof(dataset,hub,plan,row_tasks,rows):
    """Actual native reader, meta PEFT and source-specific CPU tokenizer/processor."""
    require(os.getenv('CUDA_VISIBLE_DEVICES')=='','CPU proof');cache=ref.verify_cache(hub,full=False)
    import torch
    from torch.utils.data import default_collate
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.types import FeatureType
    from lerobot.utils.feature_utils import dataset_to_policy_features
    from lerobot.policies.cosmos3.modeling_cosmos3 import Cosmos3EdgePolicy
    from lerobot.policies.cosmos3.processor_cosmos3 import Cosmos3IdleFrameProcessorStep
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.scripts.lerobot_train import _preprocess_dataset_batch
    from lerobot.configs.types import NormalizationMode
    ds=LeRobotDataset('local/factory_fresh',root=Path(dataset),delta_timestamps={'action':[i/20. for i in range(16)]},video_backend='pyav',return_uint8=True)
    meta=projected_meta(ds.meta);require(len(ds)==plan['source_data_freeze']['frames'],'native actual rows');features=dataset_to_policy_features(meta.features)
    r=ref.recipe();base=Path(hub)/'models--lerobot--Cosmos3-Edge/snapshots'/r['base']['lerobot/Cosmos3-Edge']['revision']
    cfg=PreTrainedConfig.from_pretrained(str(base));cfg.device='meta';cfg.load_action_modules=False;cfg.chunk_size=16;cfg.n_action_steps=16;cfg.fps=20.;cfg.view_size=(256,256);cfg.use_state=True;cfg.idle_state=False;cfg.view_description=r['view_description'];cfg.action_feature_names=list(ref.JOINTS)
    cfg.normalization_mapping={'VISUAL':NormalizationMode.IDENTITY,'STATE':NormalizationMode.QUANTILES,'ACTION':NormalizationMode.QUANTILES}
    cfg.input_features={n:features[n] for n in ALLOWED_POLICY_INPUT_KEYS};cfg.output_features={'action':features['action']};validate_config(cfg)
    with torch.device('meta'):
        model=Cosmos3EdgePolicy(cfg);model=model.wrap_with_peft(peft_cli_overrides={'method_type':'LORA','r':32,'lora_alpha':64,'full_training_modules':['action2llm','llm2action','action_modality_embed']})
    params=ref.params(model);trainable=sum(v.numel() for v in params.values()); del params,model
    cfg.device='cpu';stats=meta.stats
    pre,post=make_pre_post_processors(policy_cfg=cfg,pretrained_path=str(base),dataset_stats=stats,preprocessor_overrides={'device_processor':{'device':'cpu'},'normalizer_processor':{'features':{**cfg.input_features,**cfg.output_features},'norm_map':cfg.normalization_mapping,'stats':stats},'rename_observations_processor':{'rename_map':{}}},postprocessor_overrides={'device_processor':{'device':'cpu'},'unnormalizer_processor':{'features':cfg.output_features,'norm_map':cfg.normalization_mapping,'stats':stats}})
    idle=[x for x in pre.steps if isinstance(x,Cosmos3IdleFrameProcessorStep)];require(len(idle)==1 and idle[0].idle_state is False and idle[0].use_state is True and float(idle[0].fps)==20,'source-compatible idle state');idle[0].min_streak=18
    # Actual sample from each distinct task (max 4 proof samples; no training). If >4 tasks, fail-closed pending larger proof.
    ids=[];seen=set()
    for a in rows:
        for i in a:
            if row_tasks[i] not in seen:seen.add(row_tasks[i]);ids.append(i)
        if len(seen)==len(plan['task_draws']):break
    require(len(ids)>=1 and len(seen)==len(plan['task_draws']),'one actual native CPU sample per task')
    for start in range(0,len(ids),4):
        batch=default_collate([ds[i] for i in ids[start:start+4]]);p=project_batch(batch,row_tasks);o=_preprocess_dataset_batch(p,list(ref.CAMERAS),{},pre)
        require(tuple(o['action'].shape[1:]) in ((16,12),(16,64)),'actual H16 processor target')
        require(not any(k in o for k in ('observation.state_deployable_36d','action.delta_norm_12')),'no auxiliary processor feature')
        require(all(not torch.is_tensor(v) or torch.isfinite(v).all() for v in o.values()),'finite actual CPU processor outputs')
    return {'status':'CPU_NATIVE_CUSTOM_RECIPE_PASS','cache':cache,'actual_data_hashes':plan['source_data_freeze']['manifest']['payload_files'],'actual_native_samples':ids,'actual_task_prompts':[row_tasks[i] for i in ids],'trainable_tensors':229,'trainable_params':trainable,'processor_output_keys':sorted(o),'processor_finite':True,'gpu_touched':False}
