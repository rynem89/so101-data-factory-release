"""Production contact graph and native full-path force-column identity audit."""
import numpy as np
from bimanual_so101.core.contact_bindings import BINDINGS, decode_forces

def reorder_matrix(binding,matrix,actual_paths,env_path):
    expected=[env_path+"/"+p for p in binding.partners]
    if len(actual_paths)!=len(expected) or len(set(actual_paths))!=len(expected) or set(actual_paths)!=set(expected):
        raise RuntimeError(f"Incomplete contact identities for {binding.name}: {actual_paths}")
    matrix=np.asarray(matrix)
    if matrix.shape!=(1,1,len(expected),3) or not np.isfinite(matrix).all():
        raise RuntimeError(f"Invalid native normal force matrix for {binding.name}")
    return matrix[:,:, [actual_paths.index(p) for p in expected], :]

def native_numpy(a):
    return a.torch.detach().cpu().numpy() if hasattr(a,"torch") else a.detach().cpu().numpy()

def exact_contact_frames(scene):
    """Full-path ordering from installed Newton 1.9 sensor view; fail closed."""
    matrices={}; net={}; env_path=str(scene.env_prim_paths[0])
    for b in BINDINGS:
        sensor=scene[b.name]
        cv=sensor.contact_view
        if cv.sensing_type!="body" or cv.counterpart_type!="body" or sensor.num_sensors!=1:
            raise RuntimeError(f"Unexpected native contact type/cardinality {b.name}")
        labels=sensor._get_model_labels("body")
        sources=[labels[i] for i in cv.sensing_indices]
        if sources!=[env_path+"/"+b.source]:
            raise RuntimeError(f"Unexpected source identity for {b.name}: {sources}")
        actual_paths=[labels[i] for i in cv.counterpart_indices[0]]
        sd=sensor.data
        matrices[b.name]=reorder_matrix(b,native_numpy(sd.normal_force_matrix_w),actual_paths,env_path)
        net[b.name]=native_numpy(sd.net_normal_forces_w)
    return decode_forces(matrices,net)

def add_contact_graph(cfg):
    from isaaclab.sensors import ContactSensorCfg
    for b in BINDINGS:
        setattr(cfg,b.name,ContactSensorCfg(prim_path=b.source_expression,
            filter_prim_paths_expr=list(b.filters),update_period=0.0,force_threshold=0.0,
            max_contact_data_count_per_prim=256,track_friction_forces=True))
    return cfg
