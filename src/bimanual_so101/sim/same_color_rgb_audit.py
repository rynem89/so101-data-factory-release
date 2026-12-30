"""Causal Stage2 actual RGB check at calibrated projected target/platform points."""
import numpy as np
from scipy.spatial.transform import Rotation
from matplotlib.colors import rgb_to_hsv
from bimanual_so101.factory.tasks.multicolor_cube_sort import TARGET_CUBE_COLORS_RGB

def same_color_class(rgb):
    h,s,v=rgb_to_hsv(np.asarray(rgb,dtype=np.float64)/255.)
    deg=float(h*360)
    if s<.13 or v<.08:return 'unknown'
    if deg<=20 or deg>=340:return 'RedCube'
    if 65<=deg<=165:return 'GreenCube'
    if 195<=deg<=265:return 'BlueCube'
    return 'non_target_hue'

def project(world_xyz,cam_pos,cam_quat_xyzw,K):
    c=Rotation.from_quat(np.asarray(cam_quat_xyzw)).inv().apply(np.asarray(world_xyz)-np.asarray(cam_pos))
    if c[2]<=0:raise RuntimeError('same-color projection behind camera')
    q=np.asarray(K)@c
    return q[:2]/q[2]

def sample(rgb,uv):
    x,y=np.rint(uv).astype(int)
    if not (2<=x<rgb.shape[1]-2 and 2<=y<rgb.shape[0]-2):return {'uv':uv.tolist(),'class':'out_of_view'}
    patch=rgb[y-2:y+3,x-2:x+3,:3].reshape(-1,3)
    # Need actual majority color of sampled local region, not one selected favorable pixel.
    kinds=[same_color_class(v) for v in patch]
    counts={k:kinds.count(k) for k in set(kinds)}
    k=max(counts,key=counts.get)
    return {'uv':uv.tolist(),'median_rgb':np.median(patch,axis=0).tolist(),'class':k if counts[k]>=13 else 'mixed','counts':counts}

def audit_same_color_frame(rgb,cam_pos,cam_quat_xyzw,K,origin,cube_xyz_w,bin_xy_local,assignment):
    """Actual raw RGB, camera ROS XYZW and world measured cube centers at same render."""
    if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[-1]!=3:raise RuntimeError('invalid actual RGB')
    origin=np.asarray(origin)
    out={}
    for c,b in assignment.items():
        point=np.asarray(cube_xyz_w[c])+np.array([0,0,.020])
        cube=sample(rgb,project(point,cam_pos,cam_quat_xyzw,K))
        xy=np.asarray(bin_xy_local[b])
        points=[np.r_[xy+[dx,dy],.006]+origin for dx,dy in ((-.045,-.045),(-.045,0),(-.045,.045),(0,-.045),(0,.045),(.045,-.045),(.045,0),(.045,.045))]
        platform=[sample(rgb,project(p,cam_pos,cam_quat_xyzw,K)) for p in points]
        # Some rim points can be occluded by arms, cube or perspective. Need at
        # least three actual same-hue points, and no other target hue on the pad.
        matches=sum(p['class']==c for p in platform)
        wrong=[p for p in platform if p['class'] in TARGET_CUBE_COLORS_RGB and p['class']!=c]
        out[c]={'bin':b,'cube':cube,'platform_samples':platform,'matches':matches,'wrong_target_hue_samples':len(wrong),'passed':cube['class']==c and matches>=3 and not wrong}
    return {'passed':all(v['passed'] for v in out.values()),'per_target':out}
