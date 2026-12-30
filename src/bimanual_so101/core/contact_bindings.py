"""Explicit rigid-body contact graph and CPU force contracts for PhysX 6.2.

One source body per sensor, one depth-anchored rigid partner per column. Each
physical pair occurs once; reverse robot forces are reconstructed, never guessed
from a global matrix position. Static USD cardinality is not native validation.
"""
from dataclasses import dataclass
import re
import numpy as np
from .geometry import BOXES
from .so101_model import LINK_NAMES,USD_BODY_NAMES

ENVIRONMENT_PATHS=tuple(box.name for box in BOXES)  # table, floor, four walls
ROBOT_PATHS=tuple(arm+'/'+USD_BODY_NAMES[body] for arm in ('Left_Robot','Right_Robot') for body in LINK_NAMES)
ALL_PATHS=ROBOT_PATHS+('Cube',)+ENVIRONMENT_PATHS


def contact_label(path):
    if path in ROBOT_PATHS:
        arm,body=path.split('/')
        return ('left/' if arm=='Left_Robot' else 'right/')+('jaw' if body==USD_BODY_NAMES['jaw'] else body)
    if path=='Cube':return 'cube'
    if path=='Table':return 'table'
    if path in ENVIRONMENT_PATHS:return 'bin'
    raise ValueError('Unknown measured contact body: '+path)


def partner_expression(path):
    if path not in ALL_PATHS:raise ValueError('Unknown contact partner: '+path)
    parent,_,leaf=path.rpartition('/')
    return '{ENV_REGEX_NS}/'+(parent+'/' if parent else '')+'('+leaf+')'


@dataclass(frozen=True)
class ContactBinding:
    name: str
    source: str
    partners: tuple[str,...]

    @property
    def source_expression(self):return '{ENV_REGEX_NS}/'+self.source
    @property
    def filters(self):return tuple(partner_expression(path) for path in self.partners)


def bindings():
    result=[]
    for index,source in enumerate(ROBOT_PATHS):
        side='left' if source.startswith('Left_Robot/') else 'right'
        body=contact_label(source).split('/')[1]
        # Cube/obstacles for every robot link; canonical later robot bodies
        # cover every self/opposite-arm pair, including permitted adjacency.
        result.append(ContactBinding('contact_'+side+'_'+body,source,
                                     ('Cube',)+ENVIRONMENT_PATHS+ROBOT_PATHS[index+1:]))
    result.append(ContactBinding('cube_contacts','Cube',ENVIRONMENT_PATHS))
    return tuple(result)


BINDINGS=bindings()


def validate_graph(graph=BINDINGS):
    names=set();pairs=set()
    for binding in graph:
        if binding.name in names or binding.source not in ALL_PATHS or not binding.partners:
            raise ValueError('Invalid/duplicate contact source: '+str(binding))
        names.add(binding.name)
        for partner in binding.partners:
            if partner not in ALL_PATHS or partner==binding.source:raise ValueError('Self/unresolved contact pair: '+str(binding))
            pair=frozenset((binding.source,partner))
            if pair in pairs:raise ValueError('Duplicate physical contact pair: '+str(pair))
            pairs.add(pair)
    required={frozenset((a,b)) for a in ROBOT_PATHS for b in ALL_PATHS if a!=b}
    required|={frozenset(('Cube',b)) for b in ENVIRONMENT_PATHS}
    if pairs!=required:raise ValueError('Missing or unexpected measured contact pairs: '+str(required^pairs))
    return len(pairs)


def check_native_binding(binding,source_paths,filter_count,sensor_count,env_path='/World/envs/env_0'):
    expected=env_path+'/'+binding.source
    if list(source_paths)!=[expected] or sensor_count!=1 or filter_count!=len(binding.partners):
        raise RuntimeError(f'Contact binding {binding.name}: source={expected}, actual={list(source_paths)}, '
                           f'sensor_count={sensor_count}, filters={filter_count}, expected partners={binding.partners}')


def normal_matrix(binding,value):
    matrix=np.asarray(value,dtype=float)
    expected=(1,1,len(binding.partners),3)
    if matrix.shape!=expected or not np.isfinite(matrix).all():
        raise RuntimeError(f'Contact matrix {binding.name}: source={binding.source}, partners={binding.partners}, '
                           f'expected={expected}, actual={matrix.shape}; finite normal forces required')
    return matrix[0,0].copy()


def decode_forces(matrices,net_forces):
    """Normal-force vectors/N as in the original evaluator; no friction mixing.

    Missing channels, wrong shapes and unexplained net force are fatal. Zero is
    a measured zero in a validated channel, never a missing-pair fallback.
    """
    validate_graph()
    expected_names={b.name for b in BINDINGS}
    if set(matrices)!=expected_names or set(net_forces)!=expected_names:
        raise RuntimeError('Incomplete contact sensor inventory; missing data cannot be zero-filled')
    sums={path:np.zeros(3) for path in ROBOT_PATHS+('Cube',)}
    pad_values={};environment={};contacts=[]
    scales={path:0. for path in sums}
    for binding in BINDINGS:
        forces=normal_matrix(binding,matrices[binding.name])
        for partner,vector in zip(binding.partners,forces):
            magnitude=float(np.linalg.norm(vector))
            sums[binding.source]+=vector;scales[binding.source]+=magnitude
            if partner in sums:sums[partner]-=vector;scales[partner]+=magnitude
            if binding.source in ROBOT_PATHS and partner=='Cube':pad_values[contact_label(binding.source)]=magnitude
            if binding.source=='Cube':environment[partner]=magnitude
            if magnitude>=.05:
                source_label=contact_label(binding.source);target_label=contact_label(partner)
                if binding.source in ROBOT_PATHS:contacts.append((source_label,target_label,magnitude))
                if partner in ROBOT_PATHS:contacts.append((target_label,source_label,magnitude))
    residuals={}
    for binding in BINDINGS:
        net=np.asarray(net_forces[binding.name],dtype=float)
        if net.shape!=(1,1,3) or not np.isfinite(net).all():
            raise RuntimeError('Invalid net normal force channel: '+binding.name)
        residual=float(np.linalg.norm(net[0,0]-sums[binding.source]));residuals[binding.source]=residual
        # Numerical closure tolerance, not an evaluator/contact acceptance limit.
        tolerance=1e-4+1e-5*scales[binding.source]
        if residual>tolerance:
            raise RuntimeError(f'Uncovered/inconsistent contact force on {binding.source}: residual={residual}N, '
                               f'tolerance={tolerance}N; stop rather than infer no collision')
    pads=np.array([[pad_values[side+'/gripper'],pad_values[side+'/jaw']] for side in ('left','right')])
    return pads,np.array([environment[p] for p in ENVIRONMENT_PATHS]),tuple(contacts),residuals


def static_binding_audit(stage,env_paths=('/World/envs/env_0',),require_reporters=False):
    """USD rigid/schema/collider inventory; never labels native PhysX matched."""
    from pxr import Usd,UsdPhysics
    rows=[]
    for env in env_paths:
        for path in ALL_PATHS:
            prim=stage.GetPrimAtPath(env+'/'+path)
            if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):raise ValueError('Missing exact rigid body: '+env+'/'+path)
            children=list(Usd.PrimRange(prim,Usd.TraverseInstanceProxies()))
            rigid=[p for p in children if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            if [str(p.GetPath()) for p in rigid]!=[env+'/'+path]:raise ValueError('Nested/ambiguous rigid owner: '+env+'/'+path)
            schemas=prim.GetAppliedSchemas()
            reporter='PhysxContactReportAPI' in schemas
            threshold=prim.GetAttribute('physxContactReport:threshold').Get()
            if require_reporters and path in ROBOT_PATHS+('Cube',) and (not reporter or threshold!=0):
                raise ValueError('Missing/thresholded source contact reporter: '+env+'/'+path)
            collisions=[p for p in children if p.HasAPI(UsdPhysics.CollisionAPI) and p.GetAttribute('physics:collisionEnabled').Get() is not False]
            if not collisions:raise ValueError('No active colliders for '+env+'/'+path)
            rows.append(dict(path=env+'/'+path,rigid_body=True,contact_reporter=reporter,report_threshold_N=threshold,schemas=schemas,
                collision_prims=[dict(path=str(p.GetPath()),type=p.GetTypeName(),approximation=p.GetAttribute('physics:approximation').Get(),schemas=p.GetAppliedSchemas()) for p in collisions]))
        for binding in BINDINGS:
            for partner,expression in zip(binding.partners,binding.filters):
                regex=expression.replace('{ENV_REGEX_NS}',re.escape(env))
                matches=[row['path'] for row in rows if re.fullmatch(regex,row['path'])]
                if matches!=[env+'/'+partner]:raise ValueError('Non-singleton static rigid partner: '+expression)
    return dict(rows=rows,pairs_per_env=validate_graph(),sensors_per_env=len(BINDINGS),
                native_physx_cardinality_verified=False,qualification='USD/static checks only; owner Gate 1 verifies native bindings')
