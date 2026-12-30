#!/usr/bin/env python3
"""Actual CPU-only native model input checks for one explicit box source export."""
import argparse,json,os
from pathlib import Path
from bimanual_so101.data.box_source_export import check_export,PROMPT
from bimanual_so101.data.dataset_manifest import require,sha,verify_generic_manifest
from bimanual_so101.policies import cosmos_custom as c

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--export-root',type=Path,required=True);p.add_argument('--export-sha',required=True);p.add_argument('--owner-sha',required=True);p.add_argument('--hub-cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);x=p.parse_args()
    require(os.getenv('CUDA_VISIBLE_DEVICES')=='','CPU only');require(not x.out.exists(),'fresh proof output')
    data,payload=check_export(x.export_root,x.export_sha,x.owner_sha)
    from lerobot.datasets.sampler import EpisodeAwareSampler
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.configs.types import FeatureType,PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.factory import make_pre_post_processors
    import torch
    from torch.utils.data import default_collate
    ds=x.export_root/'dataset'; row_tasks=[PROMPT]*843
    sampler=EpisodeAwareSampler([0],[843],drop_n_last_frames=65,shuffle=True,seed=1000)
    rows=c.ref.ordered_batches(sampler,total=2000);draws=sum(map(len,rows));plan={'source_data_freeze':data,'task_draws':{PROMPT:draws},'eligible':len(sampler),'applied':1000,'micro':2000,'expected_draws':draws,'gpu_qualified':False}
    proof=c.cpu_native_proof(ds,x.hub_cache,plan,row_tasks,rows)
    results={}
    for name,h,drop,cls,obs in [('act',30,29,ACTConfig,1),('diffusion',32,7,DiffusionConfig,2)]:
        dt={'action':[i/20 for i in range(0 if obs==1 else -1,h if obs==1 else h-1)]}
        if obs==2:
            for k in c.ALLOWED_POLICY_INPUT_KEYS:dt[k]=[-.05,0.]
        native=LeRobotDataset('local/box_source',root=ds,delta_timestamps=dt,video_backend='pyav',return_uint8=False)
        m=c.projected_meta(native.meta);features={k:PolicyFeature(FeatureType.VISUAL,(3,480,480)) for k in c.ref.CAMERAS};features['observation.state']=PolicyFeature(FeatureType.STATE,(12,));out={'action':PolicyFeature(FeatureType.ACTION,(12,))}
        cfg=cls(device='cpu',input_features=features,output_features=out,**({'chunk_size':30,'n_action_steps':8,'temporal_ensemble_coeff':None} if obs==1 else {'horizon':32,'n_obs_steps':2,'n_action_steps':8}))
        cfg.validate_features();c.validate_config(cfg)
        pre,_=make_pre_post_processors(policy_cfg=cfg,dataset_stats=m.stats)
        b=default_collate([native[100]]);require(b['task']==[PROMPT] and tuple(b['action'].shape)==(1,h,12),'actual native action horizon')
        clean={k:v for k,v in b.items() if k in {*features,'action','action_is_pad','task'}}
        o=pre(clean);require(not any(k in o for k in ('action.delta_norm_12','observation.state_deployable_36d')) and all(not torch.is_tensor(v) or torch.isfinite(v).all() for v in o.values()),'finite no privileged processor output')
        sample=EpisodeAwareSampler([0],[843],drop_n_last_frames=drop,shuffle=False)
        results[name]={'status':'actual_native_cpu_input_pass','sample_index':100,'eligible':len(sample),'action_shape':list(b['action'].shape),'output_keys':sorted(o),'config_input_keys':list(cfg.input_features),'task':PROMPT}
    x.out.mkdir();manifest=x.out/'verified_box_payload_sha256.json';manifest.write_text(json.dumps(payload,sort_keys=True,indent=2)+'\n')
    verify_generic_manifest(ds,manifest,sha(manifest))
    data2,payload2=check_export(x.export_root,x.export_sha,x.owner_sha);require(data2==data and payload2==payload,'source unchanged')
    (x.out/'CPU_RECEIPT.json').write_text(json.dumps({'source':data,'derived_payload_manifest_sha256':sha(manifest),'cosmos_plan':plan,'cosmos_native_cpu':proof,'other_native_cpu':results,'scope':'CPU input compatibility only; no model optimizer or train execution, no source Stage2 certification'},indent=2,allow_nan=False)+'\n')
    print(json.dumps({'cosmos':proof,'other':results},indent=2))
if __name__=='__main__':main()
