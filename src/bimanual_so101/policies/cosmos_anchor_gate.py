"""Public-compatible deterministic training-anchor no-motion screen.

This deliberately uses train-source anchors (not the private old reserved set).
A pass is only permission to request separately guarded dev simulation.
"""
from __future__ import annotations
import hashlib,json,math
from pathlib import Path
import numpy as np
from . import cosmos_recipe as r
from .cosmos_portable import NATIVE_LO,NATIVE_HI

EPISODES=(0,25,50,75)
PHASES=("home","pregrasp","end_home")
ANCHOR_PROTOCOL="full_h8_open_plateau_v2"

def pregrasp_tick(jaw):
    """Eight full-open targets immediately before first actual closure departure.

    Do not locate a threshold crossed *after* closing has begun: that places
    part of the executed H8 inside the closing phase, unlike the historic test.
    No prediction, candidate score, or random seed is involved.
    """
    jaw=np.asarray(jaw)
    r.require(jaw.ndim==1 and len(jaw)>40 and np.isfinite(jaw).all(),"source jaw series")
    eps=1e-6
    early=jaw[:len(jaw)//2]
    plateau=float(np.max(early))
    r.require(plateau>=.72,"full-open source plateau")
    opened=np.flatnonzero(np.abs(early-plateau)<=eps)
    r.require(len(opened)>0,"source reaches full open")
    departure=np.flatnonzero((np.abs(early[:-1]-plateau)<=eps)&(early[1:]<plateau-eps))+1
    departure=departure[departure>opened[0]]
    r.require(len(departure)>0,"source first closing departure")
    close=int(departure[0]);tick=close-8
    r.require(tick>=20 and tick+16<=len(jaw) and np.all(np.abs(jaw[tick:close]-plateau)<=eps),"full H8 open plateau immediately before closure")
    r.require(jaw[close]<plateau-eps,"actual source closing starts just after H8")
    return tick

def arr_sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def manifest_sha(m):return hashlib.sha256(json.dumps(m,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def source_anchors(dataset):
    """12 real frames/state/action targets, no new labels or source modification."""
    import av,pyarrow.parquet as pq
    root=Path(dataset).resolve();r.data_preflight(root,full=True,profile="causal12")
    episodes=pq.read_table(root/"meta/episodes/chunk-000/file-000.parquet").to_pylist()
    table=pq.read_table(root/"data/chunk-000/file-000.parquet",columns=["observation.state","action","episode_index","index","frame_index","timestamp"])
    result=[]
    for eid in EPISODES:
        e=episodes[eid];start,end=int(e["dataset_from_index"]),int(e["dataset_to_index"])
        r.require(e["episode_index"]==eid and e["length"]==end-start,"episode map")
        ep=table.slice(start,end-start);state=np.asarray(ep["observation.state"].to_pylist(),np.float32);act=np.asarray(ep["action"].to_pylist(),np.float32)
        r.require(ep["episode_index"].to_pylist()==[eid]*len(ep) and ep["frame_index"].to_pylist()==list(range(len(ep))) and np.allclose(ep["timestamp"].to_pylist(),np.arange(len(ep))/20,atol=1e-5),"source causal order")
        middle=pregrasp_tick(act[:,5])
        ticks=(0,middle,len(ep)-40)
        r.require(all(0<=t<=len(ep)-16 for t in ticks),"valid full H16 anchors")
        imgs={k:{} for k in ("overview","left_wrist","right_wrist")}
        for cam in imgs:
            key=f"observation.images.{cam}";prefix=f"videos/{key}/"
            f=root/"videos"/key/f"chunk-{int(e[prefix+'chunk_index']):03d}"/f"file-{int(e[prefix+'file_index']):03d}.mp4"
            offset=float(e[prefix+"from_timestamp"]);wanted={round(offset+t/20,6):t for t in ticks}
            with av.open(str(f)) as container:
                stream=container.streams.video[0];stream.thread_count=1
                for frame in container.decode(stream):
                    r.require(frame.pts is not None and frame.time_base is not None,"video PTS")
                    sec=float(frame.pts*frame.time_base)
                    for when,tick in wanted.items():
                        if abs(sec-when)<1e-6:
                            r.require(tick not in imgs[cam],"duplicate frame PTS")
                            rgb=frame.to_ndarray(format="rgb24");r.require(rgb.shape==(480,480,3) and rgb.dtype==np.uint8,"native RGB")
                            imgs[cam][tick]=rgb
                    if len(imgs[cam])==len(ticks):break
            r.require(set(imgs[cam])==set(ticks),"all exact source PTS found")
        for phase,tick in zip(PHASES,ticks,strict=True):
            rgb={cam:imgs[cam][tick] for cam in imgs};q=state[tick];target=act[tick:tick+16]
            info={"episode":eid,"phase":phase,"tick":tick,"q_sha256":arr_sha(q),"target_sha256":arr_sha(target),"rgb_sha256":{k:arr_sha(v) for k,v in rgb.items()}}
            result.append((info,q,target,rgb))
    return result

def measure_gate(results,anchors):
    """Recompute all metrics from raw predictions and real source target arrays."""
    r.require(len(results)==len(anchors)==12,"exact 12 source anchors")
    metrics=[]
    for row,(info,q,target,_) in zip(results,anchors,strict=True):
        r.require(row["anchor"]==info,"exact source anchor")
        y=np.asarray(row["prediction"],np.float64);t=np.asarray(target,np.float64)
        r.require(y.shape==(16,12) and np.isfinite(y).all(),"finite H16×12")
        err=y[:8]-t[:8];gt=t[7,:5]-q[:5];pr=y[7,:5]-q[:5];den=float(np.linalg.norm(gt)*np.linalg.norm(pr))
        metrics.append({"phase":info["phase"],"oob":int(np.sum((y<NATIVE_LO)|(y>NATIVE_HI))),"rmse":float(np.sqrt(np.mean(err**2))),"jaw_plus7":float(y[7,5]),"jaw_rmse":float(np.sqrt(np.mean(err[:,5]**2))),"arm_rmse":float(np.sqrt(np.mean(err[:,:5]**2))),"left_dir_cos":float(np.dot(gt,pr)/den) if den>1e-8 else -1.,"arm_drift":float(np.max(np.abs(y[:8,[0,1,2,3,4,6,7,8,9,10]]-q[[0,1,2,3,4,6,7,8,9,10]])))})
    pre=[m for m in metrics if m["phase"]=="pregrasp"];home=[m for m in metrics if m["phase"]=="home"];end=[m for m in metrics if m["phase"]=="end_home"]
    checks={"bounds":all(m["oob"]==0 for m in metrics),"pregrasp_open":sum(m["jaw_plus7"]>=.72 for m in pre)>=3,"pregrasp_jaw_rmse":np.median([m["jaw_rmse"] for m in pre])<=.035,"pregrasp_arm_rmse":np.median([m["arm_rmse"] for m in pre])<=.028,"home_rmse":np.median([m["rmse"] for m in home])<=.022,"home_direction":all(m["left_dir_cos"]>=.95 for m in home),"end_home_drift":all(m["arm_drift"]<.052 for m in end),"end_home_rmse":np.median([m["rmse"] for m in end])<=.022}
    checks={k:bool(v) for k,v in checks.items()}
    return {"passed":all(checks.values()),"checks":checks,"metrics":metrics,"training_anchors_only":True,"physical_actions_applied":0}
