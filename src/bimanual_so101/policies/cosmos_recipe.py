"""Opt-in owner-local recipe adapter for the proven LeRobot Cosmos3-Edge rank32 line.

No model or third-party source is bundled. CPU plans never load weights or move a robot.
Fresh continuous training is a candidate, not a rerun of the historical segmented chain.
"""
from __future__ import annotations
from pathlib import Path
import hashlib, json, importlib.metadata, importlib.util, math, os, copy

ROOT=Path(__file__).resolve().parents[3]
RECIPE=ROOT/"configs/cosmos_rank32_clean100.json"
JOINTS=tuple(f"{s}_{k}" for s in ("left","right") for k in ("joint_0","joint_1","joint_2","joint_3","joint_4","gripper_0"))
CAMERAS=tuple(f"observation.images.{k}" for k in ("overview","left_wrist","right_wrist"))
MICROS=64000
UPDATES=32000
DRAWS=255997
ANCHORS=76027

def require(condition, message):
    if not condition: raise ValueError(message)

def sha(path):
    with Path(path).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def read(path):return json.loads(Path(path).read_text())

def recipe():
    r=read(RECIPE)
    require(hashlib.sha256(r["prompt"].encode()).hexdigest()==r["prompt_sha256_utf8"],"prompt changed")
    require(sha(ROOT/"manifests/clean100_sha256_manifest.json")==r["dataset_manifest_sha256"],"data manifest changed")
    return r

def native_modules():
    r=recipe()
    require(importlib.metadata.version("lerobot")==r["lerobot_version"],"native LeRobot version mismatch")
    root=Path(importlib.util.find_spec("lerobot").origin).parent
    for name,digest in r["native_module_sha256"].items():
        require(sha(root/name)==digest,f"native source mismatch: {name}")
    return root

def verify_cache(hub, *, full=False):
    r=recipe()
    result={}
    for name,model in r["base"].items():
        repo=Path(hub)/("models--"+name.replace("/","--"))
        require((repo/"refs/main").read_text().strip()==model["revision"],f"unqualified cache revision: {name}")
        snap=repo/"snapshots"/model["revision"]
        for rel,digest in model["files"].items():
            f=snap/rel
            require(f.is_file() and (f.resolve().is_relative_to(repo.resolve()) or f.resolve().is_relative_to((Path(hub)/"blobs").resolve())),f"missing or escaped cache artifact: {rel}")
            if f.name!="model.safetensors" or full:
                require(sha(f)==digest,f"cache SHA mismatch: {name}/{rel}")
        result[name]=model["revision"]
    return {"revisions":result,"model_payload_hashed":bool(full)}

def data_preflight(dataset, *, full=True, profile="historical"):
    """Exact historical or separately staged causal12 clean100 derivative."""
    from bimanual_so101.data.clean100_manifest import load_clean100_sha256_manifest,verify_dataset_sha256
    import pyarrow.parquet as pq
    root=Path(dataset)
    require(profile in ("historical","causal12"),"explicit data profile")
    if profile=="historical":
        expected=load_clean100_sha256_manifest(); allowed={"export_summary.json"}
    else:
        m=root/"sha256_manifest.json"
        require(sha(m)==recipe()["causal12_derivative_manifest_sha256"],"exact staged public-compatible causal12 manifest")
        expected=load_clean100_sha256_manifest(m)
        allowed={"sha256_manifest.json","README.md","THIRD_PARTY_NOTICES.md","LICENSE",".gitattributes"}
        from bimanual_so101.data.clean100_manifest import audit_lerobot_dataset_causality
        audit=audit_lerobot_dataset_causality(root)
        require(audit["schema_mode"]=="causal12_only","no same-tick 36D auxiliary in causal12 profile")

    # Historical export_summary outside manifest is not a policy input.
    found={f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file() and f.relative_to(root).as_posix() not in allowed}
    require(found==set(expected),"unexpected or missing dataset files")
    require(all(not (root/k).is_symlink() and (root/k).resolve().is_relative_to(root.resolve()) for k in expected),"unexpected data link")
    if full: require(verify_dataset_sha256(root,expected)["verified"],"exact 306 data hashes required")
    info=read(root/"meta/info.json")
    require(info["fps"]==20 and info["total_frames"]==82527 and info["total_episodes"]==100,"data dimensions/clock")
    for key in ("observation.state","action"): require(tuple(info["features"][key]["shape"])==(12,),"12D action/state")
    for key in CAMERAS: require(tuple(info["features"][key]["shape"]) in ((480,480,3),(3,480,480)),"camera shape")
    require(pq.read_table(root/"meta/tasks.parquet")["task"].to_pylist()==["Pick up the cube with the left arm, hand it over in mid-air to the right arm, place it in the basket, and return both arms to home."],"exact source handover task")
    t=pq.read_table(root/"meta/episodes/chunk-000/file-000.parquet",columns=["dataset_from_index","dataset_to_index"])
    a,b=t["dataset_from_index"].to_pylist(),t["dataset_to_index"].to_pylist()
    require(sum(y-x-65 for x,y in zip(a,b))==ANCHORS and min(y-x for x,y in zip(a,b))>65,"tailcap65 anchors")
    return a,b

def argv(dataset,out,profile="historical"):
    r=recipe()
    # Exact original fresh native flags, except destination and save cadence
    # (continuous candidate saves every 4K applied). No resume/remote job.
    return [("--dataset.repo_id=local/hybrid_clean100_normal" if profile=="historical" else "--dataset.repo_id=local/clean100_causal12"),f"--dataset.root={Path(dataset).resolve()}",
    "--dataset.video_backend=pyav","--trackio.enable=false",f"--output_dir={Path(out).resolve()}",
    "--job_name=so101_cosmos3_lora_clean100","--seed=1000","--batch_size=4","--num_workers=2",
    "--prefetch_factor=1","--persistent_workers=true","--steps=64000","--save_freq=8000",
    "--log_freq=50","--save_checkpoint=true","--policy.type=cosmos3_edge",
    "--policy.pretrained_path=lerobot/Cosmos3-Edge","--policy.push_to_hub=false",
    "--policy.load_action_modules=false","--policy.domain_id=0","--policy.view_size=[256, 256]",
    "--policy.use_state=true",'--policy.normalization_mapping={"VISUAL": "IDENTITY", "STATE": "QUANTILES", "ACTION": "QUANTILES"}',
    "--policy.gradient_checkpointing=true","--policy.compile_model=false","--policy.dtype=float32",
    "--policy.attn_implementation=sdpa","--policy.view_description="+r["view_description"],
    "--policy.scheduler_decay_steps=32000","--accelerator.mixed_precision=bf16",
    "--accelerator.gradient_accumulation.steps=2","--peft.method_type=LORA","--peft.r=32",
    "--peft.lora_alpha=64",'--peft.full_training_modules=["action2llm", "llm2action", "action_modality_embed"]',
    "--ema.type=power","--ema.sigma_rel=0.1","--policy.optimizer_lr=0.0005",
    "--policy.optimizer_weight_decay=0.0","--policy.optimizer_action_lr_multiplier=0.5"]

def expected_lr(step):
    factor=step/500 if step<500 else max(0.,(32000-step)/31500)
    return (.0005*factor,.00025*factor)

def check_lr(actual,step):return len(actual)==2 and all(math.isclose(a,b,abs_tol=1e-12,rel_tol=0.) for a,b in zip(actual,expected_lr(step)))

def ordered_batches(sampler,total=MICROS):
    """Reuse actual native sampler's deterministic single-process unpadded epoch order."""
    s=copy.deepcopy(sampler); rows=[]
    while len(rows)<total:
        ids=list(iter(s)); rows.extend(ids[i:i+4] for i in range(0,len(ids),4))
    return rows[:total]

def params(m):
    p={k:v for k,v in m.named_parameters() if v.requires_grad}
    require(len(p)==229 and sum(v.numel() for v in p.values())==21303296,"rank32 trainable scope")
    la={k:v for k,v in p.items() if ".lora_" in k}
    require(len(la)==224 and sum(v.numel() for v in la.values())==12845056,"LoRA112 modules")
    require(all(k.split(".")[-4] in {"q_proj_gen","k_proj_gen","v_proj_gen","o_proj_gen"} and v.ndim==2 and v.shape[0 if ".lora_A." in k else 1]==32 for k,v in la.items()),"rank/target mismatch")
    require(sum(v.numel() for k,v in p.items() if k not in la)==8458240 and all(any(s in k for s in ("action2llm","llm2action","action_modality_embed")) for k in p if k not in la),"action head scope")
    return p

def checkpoint_inventory(root):
    root=Path(root)
    require(root.is_dir() and not root.is_symlink(),"checkpoint root")
    require(not any(x.is_symlink() for x in root.rglob("*")),"symlinked checkpoint")
    return {f.relative_to(root).as_posix():sha(f) for f in sorted(root.rglob("*")) if f.is_file()}

def preflight_cpu(dataset, hub, profile="historical"):
    require(os.getenv("CUDA_VISIBLE_DEVICES")=="","hide CUDA for CPU proof")
    native_modules()
    cache=verify_cache(hub,full=False)
    a,b=data_preflight(dataset,full=True,profile=profile)
    from lerobot.datasets.sampler import EpisodeAwareSampler
    s=EpisodeAwareSampler(a,b,drop_n_last_frames=65,shuffle=True,seed=1000)
    rows=ordered_batches(s)
    require(len(s)==ANCHORS and len(rows)==MICROS and sum(map(len,rows))==DRAWS and sum(len(x)==3 for x in rows)==3,"native actual sample clocks")
    from lerobot.policies.cosmos3.processor_cosmos3 import Cosmos3IdleFrameProcessorStep
    import torch
    idle=Cosmos3IdleFrameProcessorStep(action_feature_names=list(JOINTS),fps=20.,use_state=True,idle_state=False,min_streak=18)
    require(idle.count(torch.zeros((2,16,12)),torch.zeros((2,12)),20.).tolist()==[0,0],"actual fixed-zero processor")
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.cosmos3.modeling_cosmos3 import Cosmos3EdgePolicy
    # Actual native base config, meta tensors only. No model weights or CUDA.
    r=recipe();base=Path(hub)/"models--lerobot--Cosmos3-Edge/snapshots"/r["base"]["lerobot/Cosmos3-Edge"]["revision"]
    cfg=PreTrainedConfig.from_pretrained(str(base));cfg.device="meta";cfg.load_action_modules=False;cfg.fps=20.;cfg.view_size=(256,256);cfg.use_state=True
    from lerobot.configs.types import PolicyFeature, FeatureType
    cfg.input_features={"observation.state":PolicyFeature(FeatureType.STATE,(12,)),**{k:PolicyFeature(FeatureType.VISUAL,(3,480,480)) for k in CAMERAS}}
    cfg.output_features={"action":PolicyFeature(FeatureType.ACTION,(12,))}
    with torch.device("meta"):
        m=Cosmos3EdgePolicy(cfg);m=m.wrap_with_peft(peft_cli_overrides={"method_type":"LORA","r":32,"lora_alpha":64,"full_training_modules":["action2llm","llm2action","action_modality_embed"]})
    trainable=params(m)
    return {"status":"CPU_NATIVE_RECIPE_PASS","cache":cache,"data_profile":profile,"actual_data_hashes":306,"eligible":len(s),"micros":len(rows),"expected_draws":sum(map(len,rows)),"trainable_tensors":len(trainable),"trainable_params":sum(v.numel() for v in trainable.values()),"gpu_touched":False}
