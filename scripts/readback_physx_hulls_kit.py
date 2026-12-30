#!/usr/bin/env python3
"""External Stage B helper for an already initialized, paused Isaac Sim 6.2 Kit scene.
Does not launch Kit, open/attach a scene, step the timeline or modify source USD.
Actual vendor API was used for the historical asset; this portable adapter is CPU static-tested
only, and requires a separately owner-approved external Kit/cooking session.
"""
import argparse,hashlib,itertools,json
from pathlib import Path
import numpy as np

BODIES=("base","shoulder","upper_arm","lower_arm","wrist","gripper","moving_jaw_so101_v1")
EXPECTED_COUNTS=dict(zip(BODIES,(49,33,17,33,32,17,16)))

def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(p,x):
    with Path(p).open("x") as f:json.dump(x,f,indent=2,allow_nan=False);f.write("\n")
def support(v):
    d=np.asarray([a for a in itertools.product((-1,0,1),repeat=3) if any(a)],np.float64);d/=np.linalg.norm(d,axis=1,keepdims=True)
    return (np.asarray(v,np.float64)@d.T).max(axis=0)
def verify_mesh_local_basis(raw,source,body_matrix):
    raw=np.asarray(raw,np.float64);src=np.asarray(source,np.float64);mat=np.asarray(body_matrix,np.float64)
    if raw.ndim!=2 or src.ndim!=2 or raw.shape[1]!=3 or src.shape[1]!=3 or mat.shape!=(4,4) or not all(np.isfinite(x).all() for x in (raw,src,mat)):raise ValueError("invalid geometry")
    if np.max(np.abs(np.linalg.svd(mat[:3,:3],compute_uv=False)-1))>1e-8:raise ValueError("unexpected nonrigid collider transform")
    direct=np.abs(support(raw)-support(src)).max();wrong=np.abs(support((raw-mat[3,:3])@np.linalg.inv(mat[:3,:3]))-support(src)).max()
    minerr=np.abs(raw.min(0)-src.min(0)).max()
    if not (direct<.005 and wrong>.01 and minerr<1e-6):raise ValueError(f"mesh-local basis not proven direct={direct} wrong={wrong} min={minerr}")
    return {"max_mesh_local_support_error_m":float(direct),"wrong_body_local_hypothesis_error_m":float(wrong),"aabb_min_error_m":float(minerr)}

def capture_hulls(prim,stage_id):
    from pxr import PhysicsSchemaTools
    from omni.physx import get_physx_cooking_interface
    from omni.physx.bindings._physx import PhysxCollisionRepresentationResult
    from bimanual_so101.sim.robot_usd_builder import validate_cooked_hull
    returned=[];statuses=[]
    def callback(result,hulls):
        statuses.append(str(result))
        if result!=PhysxCollisionRepresentationResult.RESULT_VALID:raise RuntimeError(f"Cook result {result}")
        for hull in hulls:
            h={"vertices":[[float(p[i]) for i in range(3)] for p in hull.vertices],"indices":[int(i) for i in hull.indices],
               "polygons":[{"index_base":int(p.index_base),"num_vertices":int(p.num_vertices),"plane":[float(p.plane[i]) for i in range(4)]} for p in hull.polygons]}
            validate_cooked_hull(h);returned.append(h)
        statuses.append("COMPLETE")
    get_physx_cooking_interface().request_convex_collision_representation(stage_id=int(stage_id),collision_prim_id=PhysicsSchemaTools.sdfPathToInt(str(prim.GetPath())),run_asynchronously=False,on_result=callback)
    if not returned or len(statuses)!=2 or statuses[-1]!="COMPLETE":raise RuntimeError("Synchronous native cook incomplete")
    return returned

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--base-usd",type=Path,required=True,help="User-owned Stage A composed USD used in initialized scene.")
    p.add_argument("--left-robot-prim",required=True);p.add_argument("--right-robot-prim",required=True);p.add_argument("--asset-root",default="/so101_new_calib");p.add_argument("--out-dir",type=Path,required=True);p.add_argument("--explicit-go",action="store_true");a=p.parse_args(argv)
    if not a.explicit_go or a.out_dir.exists() or not a.base_usd.is_file():p.error("explicit user authorization, existing local base asset and new output directory required")
    # Import vendor runtime only after explicit approval. Run inside already initialized Kit, not kitless Python.
    from isaaclab.sim.utils import get_current_stage,get_current_stage_id
    from omni.physx import get_physx_simulation_interface
    import omni.timeline
    from pxr import Usd,UsdGeom,UsdPhysics
    from bimanual_so101.sim.robot_usd_builder import _geom_hash
    if omni.timeline.get_timeline_interface().is_playing():raise RuntimeError("Pause the timeline before readback; this script never changes it")
    stage=get_current_stage();sid=int(get_current_stage_id())
    if sid!=int(get_physx_simulation_interface().get_attached_stage()):raise RuntimeError("Already-attached native PhysX stage required")
    if UsdGeom.GetStageMetersPerUnit(stage)!=1 or UsdPhysics.GetStageKilogramsPerUnit(stage)!=1:raise RuntimeError("SI stage required")
    base=Usd.Stage.Open(str(a.base_usd));cache=UsdGeom.XformCache();base_sha=sha(a.base_usd)
    def colliders(root):
        out={}
        for body in BODIES:
            bp=stage.GetPrimAtPath(f"{root}/{body}")
            if not bp.IsValid():raise RuntimeError("Missing original body")
            for prim in Usd.PrimRange(bp,Usd.TraverseInstanceProxies()):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):continue
                path=str(prim.GetPath());prefix=f"{root}/{body}/collisions/"
                if not path.startswith(prefix) or not prim.IsA(UsdGeom.Mesh):raise RuntimeError("Unexpected source collider")
                local=a.asset_root+path[len(root):]
                mat=np.asarray(cache.GetLocalToWorldTransform(prim)*cache.GetLocalToWorldTransform(bp).GetInverse(),np.float64)
                out[local]=(body,prim,mat)
        if len(out)!=17:raise RuntimeError("Expected exactly 17 authored source colliders per arm")
        return out
    left=colliders(a.left_robot_prim);right=colliders(a.right_robot_prim)
    if left.keys()!=right.keys():raise RuntimeError("Left/right collider identities differ")
    a.out_dir.mkdir(parents=True);entries=[];counts={k:0 for k in BODIES}
    for i,(local,(body,prim,mat)) in enumerate(sorted(left.items())):
        original=base.GetPrimAtPath(local);other=right[local]
        if not original.IsValid() or _geom_hash(prim)!=_geom_hash(other[1]) or _geom_hash(prim)!=_geom_hash(original) or np.max(np.abs(mat-other[2]))>1e-8:raise RuntimeError("Source/left/right collision geometry mismatch")
        hulls=capture_hulls(prim,sid);raw=np.concatenate([np.asarray(x["vertices"],np.float64) for x in hulls]);verts=np.asarray(UsdGeom.Mesh(original).GetPointsAttr().Get(),np.float64)
        basis=verify_mesh_local_basis(raw,verts,mat)
        fname=f"native_hulls_{i:02d}.json";write(a.out_dir/fname,hulls);counts[body]+=len(hulls)
        entries.append({"path":local,"body":body,"source_mesh_sha256":_geom_hash(original),"raw_hull_file":fname,"raw_hull_sha256":sha(a.out_dir/fname),"cooked_hull_count":len(hulls),"coordinate_basis":"mesh_local_verified_by_support_and_aabb","basis_audit":basis})
    if counts!=EXPECTED_COUNTS or sha(a.base_usd)!=base_sha:raise RuntimeError("Unexpected native hull counts or mutated base asset")
    write(a.out_dir/"manifest.json",{"status":"native_cooked_geometry_readback_complete_not_solver_parity","base_usd_sha256":base_sha,"total_hulls":sum(counts.values()),"per_body_hull_counts":counts,"hulls":entries,"physics_steps_explicit":0,"no_task_score":True})
    print("Native geometry manifest written. Run local CPU Stage C; then actual physical parity before claiming exact benchmark.")
if __name__=="__main__":main()
