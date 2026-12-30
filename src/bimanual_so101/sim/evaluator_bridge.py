"""Bridge Newton telemetry into the *unchanged production* task evaluator.

Explicit data only: do not synthesize contacts, gravity, effort or desired poses.
The integration must provide measured pad forces and all body-pair contacts,
including their source/target names and the full six-dimensional environment load.
This module cannot prove whether Newton returns equivalent physical forces.
"""
import numpy as np
from .m16_contract import from_native_state
from bimanual_so101.core.benchmark_core import Frame

def make_frame(*,t_s,cube_xyzw_state,left_names,right_names,left,right,tcp,desired_tcp,wrist,pads,environment,contacts):
    """Native cube [xyz,xyzw,linvelocity,angvelocity] -> production WXYZ Frame."""
    c=np.asarray(cube_xyzw_state,dtype=np.float64)
    if c.shape!=(13,) or not np.isfinite(c).all():
        raise ValueError("invalid cube state")
    c=c.copy()
    c[3:7]=c[[6,3,4,5]]
    joints={name:from_native_state(left[name],right[name],left_names,right_names).reshape(2,6)
        for name in ("q","qd","target","effort","gravity")}
    f=Frame(t_s=float(t_s),cube=c,tcp=np.asarray(tcp),desired_tcp=np.asarray(desired_tcp),
        wrist=np.asarray(wrist),pads=np.asarray(pads),environment=np.asarray(environment),
        contacts=tuple(contacts),**joints)
    f.validate()
    return f
