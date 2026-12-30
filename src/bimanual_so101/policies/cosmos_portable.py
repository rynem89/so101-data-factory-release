"""Standalone native Cosmos3-Edge serving adapter; no sibling project dependency.

Uses public LeRobot/PEFT API and saved local processor bundle. New implementation,
not a byte-identical replay or a qualified GPU policy.
"""
from __future__ import annotations
import json, math, os, threading, hashlib
from pathlib import Path
import numpy as np
from . import cosmos_recipe as r
from .policy_wire import CAMERA_NAMES, derive_flow_seed

FILES=("adapter_config.json","adapter_model.safetensors","config.json","policy_preprocessor.json",
       "policy_postprocessor.json","policy_preprocessor_step_4_normalizer_processor.safetensors",
       "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
       "tokenizer/chat_template.jinja","tokenizer/tokenizer.json","tokenizer/tokenizer_config.json")
NATIVE_LO=np.array([-1.919862,-1.745329,-1.689999,-1.658063,-2.743850,-.174533]*2)
NATIVE_HI=np.array([1.919862,1.745329,1.689999,1.658063,2.841210,1.745329]*2)

def verify_bundle(path,expected_manifest=None):
    root=Path(path).resolve();r.require(root.is_dir(),"local EMA bundle")
    files={}
    for name in FILES:
        q=root/name;r.require(q.is_file() and not q.is_symlink() and q.resolve().is_relative_to(root),f"missing/escaped bundle {name}")
        files[name]=r.sha(q)
    if expected_manifest is not None:r.require(files==expected_manifest,"EMA changed")
    cfg=r.read(root/"config.json");ad=r.read(root/"adapter_config.json");pre=r.read(root/"policy_preprocessor.json");post=r.read(root/"policy_postprocessor.json")
    r.require(cfg["type"]=="cosmos3_edge" and cfg["mode"]=="wam" and cfg["load_action_modules"] is True and cfg["use_state"] is True and cfg["chunk_size"]==16 and cfg["n_action_steps"]==16 and cfg["n_obs_steps"]==1 and cfg["num_inference_steps"]==30 and cfg["sampler"]=="unipc" and cfg["fps"]==20 and cfg["domain_id"]==0 and cfg["view_size"]==[256,256],"exact native WAM config")
    r.require(cfg["normalization_mapping"]=={"VISUAL":"IDENTITY","STATE":"QUANTILES","ACTION":"QUANTILES"} and cfg["input_features"]["observation.state"]["shape"]==[12] and cfg["output_features"]["action"]["shape"]==[12] and tuple(cfg["action_feature_names"])==r.JOINTS,"exact state/action")
    r.require(tuple(k for k,v in cfg["input_features"].items() if v["type"]=="VISUAL")==r.CAMERAS and all(cfg["input_features"][k]["shape"]==[3,480,480] for k in r.CAMERAS),"exact visual order")
    r.require(ad["r"]==32 and ad["lora_alpha"]==64 and ad["base_model_name_or_path"]=="lerobot/Cosmos3-Edge" and set(ad["target_modules"])=={"q_proj_gen","k_proj_gen","v_proj_gen","o_proj_gen"} and set(ad["modules_to_save"])=={"action2llm","llm2action","action_modality_embed"},"exact PEFT scope")
    names=[v["registry_name"] for v in pre["steps"]];r.require(names==["rename_observations_processor","to_batch_processor","device_processor","cosmos3_idle_frame_processor","normalizer_processor","cosmos3_video_canvas_processor","cosmos3_prompt_processor","cosmos3_tokenizer_processor","device_processor"],"exact saved preprocessor order")
    r.require(pre["steps"][3]["config"]["min_streak"]==18 and pre["steps"][3]["config"]["idle_state"] is False and pre["steps"][5]["config"]["camera_keys"]==list(r.CAMERAS) and pre["steps"][7]["config"]["tokenizer_name"]=="tokenizer","saved native idle/canvas/tokenizer")
    r.require([v["registry_name"] for v in post["steps"]]==["unnormalizer_processor","device_processor"],"absolute native postprocess only")
    return files

def load_processors(bundle,device):
    # The stock native loader consumes the saved artifacts rather than fresh dataset stats.
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.cosmos3.processor_cosmos3 import Cosmos3IdleFrameProcessorStep
    r.native_modules()
    cfg=PreTrainedConfig.from_pretrained(str(bundle),local_files_only=True);cfg.device=str(device)
    pre,post=make_pre_post_processors(policy_cfg=cfg,pretrained_path=str(bundle),preprocessor_overrides={"device_processor":{"device":str(device)}},postprocessor_overrides={"device_processor":{"device":"cpu"}})
    idle=[s for s in pre.steps if isinstance(s,Cosmos3IdleFrameProcessorStep)]
    r.require(len(idle)==1 and idle[0].min_streak==18 and not idle[0].idle_state,"actual saved native processor")
    return cfg,pre,post

def raw_obs(q,images,prompt):
    import torch
    r.require(prompt==r.recipe()["prompt"],"exact approved handover task")
    q=np.asarray(q);r.require(q.shape==(12,) and np.isfinite(q).all(),"measured state12")
    r.require(tuple(images)==tuple(CAMERA_NAMES) or set(images)==set(CAMERA_NAMES),"exact three cameras")
    raw={"observation.state":torch.from_numpy(np.ascontiguousarray(q,dtype=np.float32)),"task":prompt}
    for cam in CAMERA_NAMES:
        im=np.asarray(images[cam]);r.require(im.shape==(480,480,3) and im.dtype==np.uint8,"exact RGB uint8 shape")
        raw[f"observation.images.{cam}"]=torch.from_numpy(np.ascontiguousarray(im)).permute(2,0,1).float()/255.
    return raw

def prepare_single(pre,q,images,prompt):
    return pre(raw_obs(q,images,prompt))

def post_action(post,raw):
    import torch
    r.require(isinstance(raw,torch.Tensor) and tuple(raw.shape)==(1,16,12),"native H16×12")
    out=post(raw.to(dtype=torch.float32))
    r.require(isinstance(out,torch.Tensor) and tuple(out.shape)==(1,16,12),"native postprocess H16×12")
    ans=np.ascontiguousarray(out.detach().cpu().numpy()[0],dtype=np.float32)
    r.require(np.isfinite(ans).all(),"nonfinite action")
    return ans

def load_native_model(bundle,hub,device):
    import torch
    from lerobot.policies.factory import get_policy_class
    from peft import PeftConfig,PeftModel,get_peft_model_state_dict
    from safetensors.torch import load_file
    cfg,pre,post=load_processors(bundle,device)
    cfg.dtype=torch.bfloat16;cfg.device=str(device)
    cache=r.verify_cache(hub,full=True)
    rev=r.recipe()["base"]["lerobot/Cosmos3-Edge"]["revision"]
    base=Path(hub)/"models--lerobot--Cosmos3-Edge/snapshots"/rev
    cls=get_policy_class("cosmos3_edge");pc=PeftConfig.from_pretrained(str(bundle))
    native=cls.from_pretrained(str(base),config=cfg,local_files_only=True,strict=True)
    policy=PeftModel.from_pretrained(native,str(bundle),config=pc,is_trainable=False,local_files_only=True)
    loaded=get_peft_model_state_dict(policy);saved=load_file(str(Path(bundle)/"adapter_model.safetensors"))
    r.require(set(loaded)==set(saved) and len(saved)==229 and sum(x.numel() for x in saved.values())==21303296,"actual complete PEFT tensor set")
    max_cast=0.
    for k,t in loaded.items():
        ref=saved[k];actual=t.detach().cpu()
        r.require(actual.shape==ref.shape and torch.equal(actual,ref.to(actual.dtype)) and torch.isfinite(actual).all(),f"PEFT load mismatch: {k}")
        max_cast=max(max_cast,float((actual.float()-ref.float()).abs().max()))
    policy.to(device).eval()
    r.require(not any(t.requires_grad for t in policy.parameters()),"frozen inference")
    return policy,cfg,pre,post,{"cache":cache,"loaded_adapter_tensors":len(saved),"loaded_adapter_max_dtype_cast_abs":max_cast}

def verified_wire_hello(client, manifest_digest, *, mock=False):
    """Read typed HELLO and full raw metadata without changing legacy protocol."""
    typed=client.hello()
    raw,_=client._request({"cmd":"HELLO"})
    required={"policy_type":"cosmos3_edge","prediction_horizon":16,"execution_horizon":8,
              "action_width":12,"action_representation":"absolute_q_target","relative_action_anchor":"none",
              "dtype":"float32" if mock else "bfloat16","supports_batch":True,"supports_noise":False,
              "supported_cameras":list(CAMERA_NAMES)}
    r.require(all(typed.get(k)==v and raw.get(k)==v for k,v in required.items()),"actual typed/raw native HELLO")
    required_raw={"ema_manifest_sha256":manifest_digest,"prompt_sha256":r.recipe()["prompt_sha256_utf8"],
                  "flow_seed":0,"flow_replicate":0,"n_obs_steps":1,"inference_micro_batch":1,"mock":mock}
    r.require(all(raw.get(k)==v for k,v in required_raw.items()) and raw.get("noise_shape") is None,"actual bound native HELLO")
    return raw

class CosmosBackend:
    def __init__(self,bundle,hub,device="cuda:0",*,flow_seed=0,manifest=None,mock_components=None):
        self.bundle=Path(bundle).resolve();self.files=verify_bundle(bundle,manifest)
        self.device=str(device);self.flow_seed=int(flow_seed);self.prompt=r.recipe()["prompt"];self._lock=threading.Lock();self._ready={}
        if mock_components is None:
            r.require(self.device=="cuda:0" and os.getenv("HF_HUB_OFFLINE")=="1" and os.getenv("TRANSFORMERS_OFFLINE")=="1","offline CUDA only")
            self.policy,self.cfg,self.pre,self.post,self.load_proof=load_native_model(bundle,hub,self.device)
            self.mock=False
        else:
            r.require(self.device=="cpu","mock CPU only")
            self.policy,self.cfg,self.pre,self.post=mock_components;self.load_proof={"mock":True};self.mock=True
    def hello_metadata(self):
        return {"policy_type":"cosmos3_edge","policy_path":str(self.bundle),"prediction_horizon":16,"execution_horizon":8,"action_width":12,"action_representation":"absolute_q_target","relative_action_anchor":"none","dtype":"bfloat16" if not self.mock else "float32","server_vram_mib":self._vram_mib(),"supports_batch":True,"supports_noise":False,"noise_shape":None,"supported_cameras":list(CAMERA_NAMES),"flow_seed":self.flow_seed,"flow_replicate":0,"n_obs_steps":1,"inference_micro_batch":1,"prompt_sha256":r.recipe()["prompt_sha256_utf8"],"ema_manifest_sha256":hashlib.sha256(json.dumps(self.files,sort_keys=True,separators=(",",":")).encode()).hexdigest(),"mock":self.mock}
    def _vram_mib(self):
        import torch
        return float(torch.cuda.memory_allocated(self.device))/1048576 if self.device.startswith("cuda") else 0.
    def reset(self,*,episode_id,reset_epoch,task_prompt):
        r.require(task_prompt==self.prompt,"prompt changed")
        self._ready[int(episode_id)]=int(reset_epoch)
        self.policy.reset()
        return {"status":"ready"}
    def reset_batch(self,*,episode_ids,reset_epochs,task_prompt):
        for i,e in zip(episode_ids,reset_epochs,strict=True):self.reset(episode_id=i,reset_epoch=e,task_prompt=task_prompt)
        return {"status":"ready"}
    def infer_chunk(self,*,episode_id,reset_epoch,control_tick,generation_id,q_measured_12,obs_deployable_36d,images,task_prompt,noise=None):
        import torch
        # Do not consume auxiliary state or permit synthesized action noise; WAM samples coupled video/action latents.
        r.require(noise is None and self._ready.get(int(episode_id))==int(reset_epoch),"invalid noise/reset epoch")
        r.require(task_prompt==self.prompt,"prompt mismatch")
        q=np.asarray(q_measured_12)
        if q.shape==(1,12):
            q=q[0];images={k:np.asarray(v)[0] for k,v in images.items()}
        seed=derive_flow_seed(self.flow_seed,f"ep_{int(episode_id)}",0,int(control_tick))
        with self._lock,torch.inference_mode():
            obs=prepare_single(self.pre,q,images,task_prompt)
            forks=[torch.device(self.device)] if self.device.startswith("cuda") else []
            with torch.random.fork_rng(devices=forks):
                torch.manual_seed(seed)
                if forks:
                    with torch.cuda.device(self.device):torch.cuda.manual_seed(seed)
                raw=self.policy.predict_action_chunk(obs)
            action=post_action(self.post,raw)
        return action,{"action_representation":"absolute_q_target","relative_action_anchor":"none","server_vram_mib":self._vram_mib(),"used_noise":False,"derived_seed":seed}
    def infer_batch(self,*,episode_ids,reset_epochs,control_ticks,generation_id,q_measured_12,obs_deployable_36d,images,task_prompt,noise=None):
        r.require(noise is None,"no external action noise in coupled WAM")
        rows=[self.infer_chunk(episode_id=i,reset_epoch=e,control_tick=t,generation_id=generation_id,q_measured_12=q_measured_12[j],obs_deployable_36d=None,images={k:v[j] for k,v in images.items()},task_prompt=task_prompt)[0] for j,(i,e,t) in enumerate(zip(episode_ids,reset_epochs,control_ticks,strict=True))]
        return np.ascontiguousarray(np.stack(rows)),{"action_representation":"absolute_q_target","relative_action_anchor":"none","server_vram_mib":self._vram_mib(),"used_noise":False}
