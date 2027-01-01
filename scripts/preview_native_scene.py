#!/usr/bin/env python3
"""Optional kitless Newton RTX window, static inspection only, no demonstration/physics step."""
import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import subprocess

# Source exo_front_top_v2 in configs/camera_presets_library.json. This is
# an independent inspection viewport, not a replacement for any policy sensor.
VIEW_EYE=(0.0,-0.64,0.68)
VIEW_TARGET=(0.0,-0.08,0.05)
VIEW_SIZE=(1440,1080)
# Lab 3.1 adds a viewer camera with 15.2908mm vertical aperture. Rescale
# the source preset's 14mm focal /20.955mm aperture to retain its vertical FOV.
VIEW_FOCAL_MM=14.0*15.2908/20.955
VIEW_VFOV_DEG=math.degrees(2*math.atan(20.955/(2*14.0)))

TASKS = ("cube_handover_v1", "cooperative_stack_bimanual_v1", "multicolor_cube_sort_v1", "loaded_box_transfer")
SENSOR_KEYS=("overview","left_wrist","right_wrist")
SENSOR_HW=(480,480)
DEFAULT_PREVIEW_SEEDS={
    "cube_handover_v1": 991100,
    "cooperative_stack_bimanual_v1": 991050,
    "multicolor_cube_sort_v1": 996800,
}
REVIEWED_RIGID_PREVIEW={
    "cooperative_stack_bimanual_v1": (991050,"731f3bdf00a9057cb26b929870f1cb1fe6459865bde80061f7fc72db28bef55e"),
    "multicolor_cube_sort_v1": (996800,"9f545e6133ac12ce83d9275062353e2ef3cb0e2006c830dbcb5cbe3b291dfc0f"),
}
def need(ok, message):
    if not ok:
        raise ValueError(message)

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def require_supported_inspector(args):
    bundle=getattr(args,"plan_bundle_dir",None);digest_arg=getattr(args,"expected_bundle_manifest_sha256",None)
    if args.task=="cube_handover_v1":
        need(bundle is None and digest_arg is None,"Handover preview uses its actual ScheduleGen case, not a rigid bundle")
        return
    need(args.task in ("cooperative_stack_bimanual_v1","multicolor_cube_sort_v1"),"Unsupported native static viewer task: "+str(args.task))
    if bundle is not None:
        need(not getattr(args,"show_storage",False),"No inactive storage pad exists in this rigid source")
        return
    need(digest_arg is None,"--expected-bundle-manifest-sha256 requires --plan-bundle-dir")
    need(not getattr(args,"show_storage",False),"No inactive storage pad exists in this rigid task")


def sensor_config_evidence(scene_cfg):
    rows={}
    for name in SENSOR_KEYS:
        c=getattr(scene_cfg,name);spawn=c.spawn
        need((int(c.height),int(c.width))==SENSOR_HW and "rgb" in c.data_types,
             "Original 480x480 RGB sensor required: "+name)
        rows[name]={"prim_path":str(c.prim_path),"shape_hw":[int(c.height),int(c.width)],
                    "offset_position_m":list(c.offset.pos),"offset_quat_xyzw":list(c.offset.rot),
                    "offset_convention":str(c.offset.convention),"focal_length_mm":float(spawn.focal_length),
                    "horizontal_aperture_mm":float(spawn.horizontal_aperture),
                    "vertical_aperture_mm":float(spawn.vertical_aperture),
                    "clipping_range_m":list(spawn.clipping_range)}
    return rows


def build(args,layout=None):
    from bimanual_so101.core.dual_assets import build_asset_contract, dual_asset_contract_digest
    from bimanual_so101.sim.task_scene_builders import build_task_native_scene_cfg
    from isaaclab.visualizers.visualizer_cfg import VisualizerCfg, WindowCfg
    from isaaclab_visualizers.newton import NewtonGLBackendCfg
    contract = build_asset_contract(args.robot_usd_path, args.analytical_usd_path,
                                    args.analytical_manifest_path, args.analytical_manifest_sha256)
    kwargs_scene={}
    if layout and layout.get("source_plan_manifest_sha256"):
        kwargs_scene={"environment_profile":layout["scene_profile"],"arm_layout_preset":layout["arm_layout"],
                      "home_pose_preset":layout["home_pose"],"scene_overrides":layout["applied_overrides"],
                      "overview_camera_preset":layout["overview_camera_preset"],"custom_camera_poses":layout["custom_camera_poses"]}
    scene = build_task_native_scene_cfg(args.task, physics_backend="ov_physx",
             renderer_variant="ovrtx_pathtraced", motor_profile_name="ov_physx_fallback",
             robot_usd_path=args.robot_usd_path, num_envs=1, enable_cameras=True,
             enable_contacts=False, resolution_hw=(480,480),**kwargs_scene)
    if kwargs_scene:
        need(set(scene.object_attr_map)==set(layout["source_object_poses"]) and getattr(scene.scene,"DistractorParkPad",None) is None,"Exact rigid source object inventory differs or unexpected inactive storage")
        layout["object_poses_local_xyz_xyzw"]={scene.object_attr_map[n]:v for n,v in layout["source_object_poses"].items()}
        layout["native_object_attr_map"]=dict(scene.object_attr_map)
        if args.task=="multicolor_cube_sort_v1":
            layout["bin_colors_rgb"]=scene.bin_colors_rgb
    scene.sim.visualizer_cfgs = [VisualizerCfg(backend=NewtonGLBackendCfg(
        initial_renderer="rtx", rtx_camera=True, enable_picking=False),
        eye=VIEW_EYE, lookat=VIEW_TARGET, focal_length=VIEW_FOCAL_MM, window=WindowCfg(size=VIEW_SIZE))]
    kwargs = {"headless":False, "visualizer":"newton_rtx", "device":"cuda:0", "enable_cameras":True}
    return scene, kwargs, dual_asset_contract_digest(contract)

def preview_layout(args):
    """Actual accepted CPU ScheduleGen/task case, no trajectory execution or file output."""
    require_supported_inspector(args)
    if args.task!="cube_handover_v1":
        from bimanual_so101.factory.contracts import canonical_so101_embodiment
        from bimanual_so101.data.batched_factory import (_parse_task_required_objects,_load_task_plan_case_trajectory,
            _build_stage1_task_reset_object_poses,resolve_stage1_task_reset_drop_clearance_m)
        from bimanual_so101.core.home_poses import home_pose_q_2x6
        if getattr(args,"plan_bundle_dir",None) is not None:
            from bimanual_so101.factory.stage_bridge import load_and_verify_plan_bundles
            pin=getattr(args,"expected_bundle_manifest_sha256",None)
            d=load_and_verify_plan_bundles(args.plan_bundle_dir,expected_task_id=args.task,
                expected_embodiment=canonical_so101_embodiment(arm_layout_preset="tabletop_parallel_v1",home_pose_preset="folded_home_v1"),
                expected_bundle_manifest_sha256=pin,expected_num_cert_envs=1,expected_num_render_envs=1,
                expected_environment_profile="m16_hybrid_legacy_overhead_v1",expected_resolution_hw=SENSOR_HW,
                expected_renderer_variant="ovrtx_pathtraced")
            cases=d["planned_cases"];js=d["job_spec"];pin=d["bundle_manifest_sha256"]
            c=cases[0];ov=c["applied_overrides"];req=_parse_task_required_objects(args.task,ov)
            tr,objs=_load_task_plan_case_trajectory(c,req)
            if args.task=="multicolor_cube_sort_v1":
                from bimanual_so101.data.multicolor_relay_runtime import verify_supported_relay_prefix
                verify_supported_relay_prefix(c,manifest_sha=pin,traj=tr)
            poses={n:_build_stage1_task_reset_object_poses([objs],n,n_envs=1,b_sz=1,settle_ticks=0)[0].astype(float).tolist() for n in req}
            return {"task_id":args.task,"seed":int(c["seed"]),"category":str(c["category"]),"source_plan_manifest_sha256":pin,
                    "source_plan_json_sha256":digest(Path(c["json_path"])),"source_plan_npz_sha256":digest(Path(c["npz_path"])),
                    "scene_profile":js["environment_profile"],"arm_layout":js["arm_layout_preset"],"home_pose":js["home_pose_preset"],
                    "overview_camera_preset":js["overview_camera_preset"],"custom_camera_poses":js["custom_camera_poses"],
                    "applied_overrides":ov,"home_q12":home_pose_q_2x6(js["home_pose_preset"]).reshape(12).tolist(),
                    "source_object_poses":poses,"not_physically_settled_or_certified":True,
                    "static_preview_drop_clearance_m":resolve_stage1_task_reset_drop_clearance_m(0),
                    "physical_stage1_temporary_drop_clearance_m":resolve_stage1_task_reset_drop_clearance_m(12)}
        # On-the-fly CPU plan for any valid seed (no manual --plan-bundle-dir / --bundle-sha required).
        import numpy as np
        from bimanual_so101.factory.stage_bridge import _derive_objects_init_xyzw
        from bimanual_so101.factory.tasks import get_task_spec
        from bimanual_so101.factory.generators import get_generator
        seed=DEFAULT_PREVIEW_SEEDS[args.task] if args.seed is None else int(args.seed)
        need(0<=seed<2**32,"Valid nonnegative preview seed required")
        ov={"color_to_bin":{"RedCube":"BinCenter","BlueCube":"BinRight","GreenCube":"BinLeft"}} if args.task=="multicolor_cube_sort_v1" else {}
        spec=get_task_spec(args.task);emb=canonical_so101_embodiment(arm_layout_preset="tabletop_parallel_v1",home_pose_preset="folded_home_v1")
        art=get_generator(spec.default_generator_id).plan_episode(spec,emb,seed,category="randomized",scene_overrides=ov)
        req=_parse_task_required_objects(args.task,art.applied_overrides)
        raw_objs=_derive_objects_init_xyzw(args.task,art.scene_params)
        objs={k:np.asarray(raw_objs[k],dtype=np.float64) for k in req if k in raw_objs}
        need(set(objs)==set(req),"On-the-fly CPU plan missing required object poses")
        poses={n:_build_stage1_task_reset_object_poses([objs],n,n_envs=1,b_sz=1,settle_ticks=0)[0].astype(float).tolist() for n in req}
        return {"task_id":args.task,"seed":seed,"category":"randomized","source_plan_manifest_sha256":"on_the_fly_cpu_preview",
                "scene_profile":"m16_hybrid_legacy_overhead_v1","arm_layout":"tabletop_parallel_v1","home_pose":"folded_home_v1",
                "overview_camera_preset":None,"custom_camera_poses":{},
                "applied_overrides":dict(art.applied_overrides),"home_q12":home_pose_q_2x6("folded_home_v1").reshape(12).tolist(),
                "source_object_poses":poses,"not_physically_settled_or_certified":True,
                "static_preview_drop_clearance_m":resolve_stage1_task_reset_drop_clearance_m(0),
                "physical_stage1_temporary_drop_clearance_m":resolve_stage1_task_reset_drop_clearance_m(12)}
    from bimanual_so101.data.batched_factory import (_plan_single_seed_worker,_build_clutter_meta,
        _resolve_distractor_pose_local,FOLDED_HOME_Q_6)
    seed=991100 if args.seed is None else args.seed
    need(0<=seed<2**32,"Valid nonnegative preview seed required")
    x=_plan_single_seed_worker(("cat1_normal",seed,"cluttered_room_v1",
                              "parity_15mm_10deg",1050,8,None,False,0.))
    need(x.get("ok") and x["case"]["cpu_gates_passed"],"No CPU-accepted configured preview layout for seed")
    c=x["case"];placements=c["distractor_placements"];pls={p["slot_name"]:p for p in placements}
    data,specs=_build_clutter_meta()
    need(set(pls)==set(specs) and sum(bool(p["active"]) for p in placements)==4,
         "Expected canonical four active table distractors and one parked")
    poses={"cube":list(c["cube_pose_xyz_xyzw"])}
    for slot in specs:
        pos,quat=_resolve_distractor_pose_local(slot,pls,data,specs)
        poses[slot]=list(pos)+list(quat)
    return {"task_id":"cube_handover_v1","seed":seed,"category":"cat1_normal","scene_profile":"cluttered_room_v1",
            "workspace_mode":"parity_15mm_10deg","attempts_used":c["attempts_used"],
            "cpu_gates_passed":True,"arm_layout":"tabletop_parallel_v1",
            "home_pose":"folded_home_v1","home_q12":list(FOLDED_HOME_Q_6+FOLDED_HOME_Q_6),
            "active_slots":sorted(k for k,v in pls.items() if v["active"]),
            "parked_slots":sorted(k for k,v in pls.items() if not v["active"]),
            "object_poses_local_xyz_xyzw":poses,"not_physically_settled_or_certified":True}

def storage_visibility_names(layout, show_storage=False):
    """Scope the render-only option to the one genuinely inactive source slot and its pad."""
    if layout is None:
        return {}, "nominal_unchanged"
    if layout.get("source_plan_manifest_sha256"):
        return {n:True for n in sorted(layout["object_poses_local_xyz_xyzw"])}, "all_source_rigid_objects_visible"
    from bimanual_so101.core.cluttered_room_dr import PARK_PAD_NAME
    active=set(layout["active_slots"]); parked=set(layout["parked_slots"])
    need(len(active)==4 and len(parked)==1 and active.isdisjoint(parked)
         and active|parked==set(layout["object_poses_local_xyz_xyzw"])-{"cube"},
         "Visibility scope must match exact accepted layout")
    expected={n:True for n in active|{"cube"}}
    expected.update({n:bool(show_storage) for n in parked|{PARK_PAD_NAME}})
    return dict(sorted(expected.items())), "authored_storage_visible" if show_storage else "workspace_only_render"


def configure_storage_visibility(scene_cfg, layout, show_storage=False):
    """SpawnerCfg.visible is USD Imageable visibility, not collision or rigid-body state."""
    expected,profile=storage_visibility_names(layout,show_storage)
    paths={}
    for name,visible in expected.items():
        obj=getattr(scene_cfg,name)
        raw=str(obj.prim_path)
        prefix="{ENV_REGEX_NS}/"
        need(raw.startswith(prefix) and raw[len(prefix):].isidentifier(),
             "Visibility requires exact single native asset prim: "+raw)
        paths[name]=raw[len(prefix):]
        need(obj.spawn.visible is True,"Unexpected preexisting visibility: "+name)
        if not visible: obj.spawn.visible=False
    need(len(set(paths.values()))==len(paths),"Duplicate native visibility prim paths")
    return {"profile":profile,"expected_visible":expected,"native_prim_leaf_by_scene_key":paths,"physics_unchanged":True}


def verify_storage_visibility(stage, env_path, admission):
    from pxr import Usd,UsdGeom,UsdPhysics
    out={}
    for name,expected in admission["expected_visible"].items():
        path=env_path+"/"+admission["native_prim_leaf_by_scene_key"][name]
        prim=stage.GetPrimAtPath(path)
        need(prim.IsValid() and bool(UsdGeom.Imageable(prim)),"Missing native imageable prim: "+path)
        actual=UsdGeom.Imageable(prim).ComputeVisibility()!=UsdGeom.Tokens.invisible
        colliders=[p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.CollisionAPI)]
        need(actual==expected and colliders and all(UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is True for p in colliders),
             "Native visibility or collision proof failed: "+path)
        out[name]={"prim_path":path,"visible":actual,"collision_prims":[str(p.GetPath()) for p in colliders]}
    return {**admission,"actual":out,"verified_usd_visibility_and_collision":True}


def apply_preview_reset(scene, sim, layout):
    """Same initial joint/object writes as handover certification; no settle or expert actions."""
    import numpy as np
    import torch
    from bimanual_so101.core.task_contract import to_native_arm_targets,from_native_arm_state
    from bimanual_so101.sim.newton_runtime import _to_numpy
    before=sim.get_physics_step_count()
    if layout is None:
        sim.forward();need(sim.get_physics_step_count()==before,"Forward changed physics steps")
        return {"scope":"native nominal authored static scene","physics_steps_during_layout":0,
                "seeded_handover_layout":False}
    la,ra=scene["left_arm"],scene["right_arm"]
    native=to_native_arm_targets(np.asarray(layout["home_q12"]),la.joint_names,ra.joint_names)
    for arm,q in zip((la,ra),native,strict=True):
        qt=torch.as_tensor(q,dtype=torch.float32,device=scene.device).unsqueeze(0)
        arm.write_joint_state_to_sim(qt.clone(),torch.zeros_like(qt))
        arm.actuators.target_command.set_position_index(value=qt.clone())
    origins=scene.env_origins.to(device=scene.device,dtype=torch.float32)
    zero=torch.zeros((1,6),device=scene.device,dtype=torch.float32)
    for name,pose in layout["object_poses_local_xyz_xyzw"].items():
        obj=scene[name];pt=torch.as_tensor(pose,dtype=torch.float32,device=scene.device).unsqueeze(0)
        pt[:,:3]+=origins
        obj.write_root_link_pose_to_sim(pt)
        obj.write_root_com_velocity_to_sim(zero.clone())
    scene.write_data_to_sim();sim.forward()
    need(sim.get_physics_step_count()==before,"Preview wrote initialization but stepped physics")
    q=from_native_arm_state(_to_numpy(la.data.joint_pos)[0],_to_numpy(ra.data.joint_pos)[0],la.joint_names,ra.joint_names)
    qd=from_native_arm_state(_to_numpy(la.data.joint_vel)[0],_to_numpy(ra.data.joint_vel)[0],la.joint_names,ra.joint_names)
    need(np.max(np.abs(q-np.asarray(layout["home_q12"])))<1e-5 and np.max(np.abs(qd))<1e-5,
         "Actual native home pose/rate differs from configured reset")
    measurements={}
    origin=_to_numpy(origins)[0]
    for name,expected in layout["object_poses_local_xyz_xyzw"].items():
        obj=scene[name];p=_to_numpy(obj.data.root_link_pose_w)[0].astype(float)
        p[:3]-=origin
        v=_to_numpy(obj.data.root_com_vel_w)[0].astype(float)
        e=np.asarray(expected,dtype=float);need(p.shape==(7,) and v.shape==(6,) and np.isfinite(p).all() and np.isfinite(v).all(),"Measured pose/rate invalid")
        need(np.linalg.norm(p[:3]-e[:3])<1e-5 and min(np.linalg.norm(p[3:]-e[3:]),np.linalg.norm(p[3:]+e[3:]))<1e-5
             and np.max(np.abs(v))<1e-5,"Actual native reset object differs from configured pose: "+name)
        measurements[name]={"pose_local_xyz_xyzw":p.tolist(),"com_velocity":v.tolist()}
    return {"scope":"native initialized exact task source before settling; no expert/policy actions",
            "physics_steps_during_layout":0,"seeded_handover_layout":layout.get("task_id","cube_handover_v1")=="cube_handover_v1","layout":layout,
            "actual_q12":q.tolist(),"actual_qd12":qd.tolist(),"actual_objects":measurements}

def plan(args):
    require_supported_inspector(args)
    from isaaclab.app.sim_launcher import validate_launch
    layout=preview_layout(args)
    scene, kwargs, asset = build(args,layout)
    visibility=configure_storage_visibility(scene.scene,layout,getattr(args,"show_storage",False))
    sensor_config=sensor_config_evidence(scene.scene)
    _, kit_sources = validate_launch(scene, kwargs)
    viz = scene.sim.visualizer_cfgs[0].backend
    need(not kit_sources and type(scene.sim.physics).__name__=="OvPhysxCfg", "Kitless OVPhysX required")
    need(viz.initial_renderer=="rtx" and viz.rtx_camera_path and not viz.enable_picking, "Native RTX window without object picking")
    need(all(hasattr(scene.scene,c) for c in ("overview","left_wrist","right_wrist")), "Original three cameras")
    vcfg=scene.sim.visualizer_cfgs[0]
    camera=getattr(scene.scene,viz.rtx_camera_path.rsplit("/",1)[-1])
    need(tuple(camera.offset.pos)==VIEW_EYE and tuple(vcfg.lookat)==VIEW_TARGET
         and abs(camera.spawn.focal_length-VIEW_FOCAL_MM)<1e-8
         and abs(camera.spawn.vertical_aperture-15.2908)<1e-8,
         "Launcher did not create the requested independent viewport")
    return {"scope":"STATIC_NATIVE_ENVIRONMENT_PREVIEW_NONCERTIFYING", "task":args.task,
            "asset_contract_digest":asset, "renderer":"ovrtx_pathtraced", "physics":"OvPhysxCfg",
            "visualizer":"newton_rtx", "kit_sources":[],"viewer_camera_path":viz.rtx_camera_path,
            "viewer_eye_m":list(VIEW_EYE),"viewer_target_m":list(VIEW_TARGET),
            "viewer_focal_mm":VIEW_FOCAL_MM,"viewer_vertical_fov_degrees":VIEW_VFOV_DEG,
            "viewer_image_wh":[camera.width,camera.height],
            "original_cameras":["overview","left_wrist","right_wrist"],"object_picking":False,
            "max_total_vram_mib":int(args.max_total_vram_mib),"max_idle_vram_mib":int(args.max_idle_vram_mib),
            "min_admission_ram_gib":float(args.min_admission_ram_gib),"hard_min_ram_gib":float(args.hard_min_ram_gib),
            "configured_layout":layout,"storage_visibility":visibility,
            "viewer_show_controls":getattr(args,"show_controls",False),"native_frame_capture_render_ui":getattr(args,"show_controls",False),
            "sensor_config":sensor_config,"capture_sensors":bool(getattr(args,"capture_sensors",False) or getattr(args,"view","perspective")!="perspective"),"selected_view":getattr(args,"view","perspective"),
            "physics_steps_after_reset":0,"no_policy_or_expert_commands":True,
            "wall_s":args.wall_s,"display_seconds":args.display_seconds,"max_total_vram_mib":args.max_total_vram_mib,
            "max_idle_vram_mib":args.max_idle_vram_mib,"source_sha256":digest(Path(__file__)),
            "gpu_window_verified":False}

def initial_camera_evidence(camera):
    """Verify the native navigation camera used by the RTX viewport."""
    import numpy as np
    pos=np.asarray(tuple(camera.pos),dtype=float)
    front=np.asarray(tuple(camera.get_front()),dtype=float)
    direction=np.asarray(VIEW_TARGET)-np.asarray(VIEW_EYE)
    direction=direction/np.linalg.norm(direction)
    need(np.isfinite(pos).all() and np.isfinite(front).all()
         and np.linalg.norm(pos-VIEW_EYE)<.001
         and np.linalg.norm(front-direction)<.002
         and abs(float(camera.fov)-VIEW_VFOV_DEG)<.1,
         "Native viewer did not start at the requested tabletop framing")
    return {"native_eye_m":pos.tolist(),"native_front":front.tolist(),
            "native_vertical_fov_degrees":float(camera.fov)}

def configure_viewer_controls(viewer, show_controls=False):
    """Use Newton ViewerGUI's own H-key display option, not scene or camera changes."""
    need(hasattr(viewer,"show_ui") and isinstance(viewer._display_options_user,dict)
         and viewer.gui is not None,"Installed Newton GUI controls unavailable")
    viewer.show_ui=bool(show_controls)
    viewer._display_options_user["show_ui"]=bool(show_controls)
    need(viewer.show_ui==bool(show_controls) and viewer.gui.show_ui==bool(show_controls),
         "Native viewer controls preference did not take effect")


def _verify_win32_window_visible(hwnd, user32=None):
    """Fail-closed typed Win32 HWND validity, visibility, and non-empty rect check."""
    import ctypes
    from ctypes import wintypes

    hwnd_val = int(hwnd or 0)
    need(hwnd_val > 0, "Win32 window handle (HWND) must be positive")
    u32 = user32 if user32 is not None else ctypes.windll.user32
    u32.IsWindow.argtypes = [wintypes.HWND]
    u32.IsWindow.restype = wintypes.BOOL
    u32.IsWindowVisible.argtypes = [wintypes.HWND]
    u32.IsWindowVisible.restype = wintypes.BOOL
    u32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    u32.GetWindowRect.restype = wintypes.BOOL

    h = wintypes.HWND(hwnd_val)
    need(bool(u32.IsWindow(h)), f"Invalid Win32 HWND: {hwnd_val}")
    need(bool(u32.IsWindowVisible(h)), f"Win32 HWND {hwnd_val} is not visible/mapped")
    rect = wintypes.RECT()
    need(bool(u32.GetWindowRect(h, ctypes.byref(rect))), f"GetWindowRect failed for Win32 HWND {hwnd_val}")
    need(rect.right > rect.left and rect.bottom > rect.top, f"Win32 HWND {hwnd_val} has empty window rect")
    return {
        "hwnd": hwnd_val,
        "left": int(rect.left),
        "top": int(rect.top),
        "right": int(rect.right),
        "bottom": int(rect.bottom),
    }


def live_window_evidence(sim, viz, start_frame, show_controls=False):
    """Prove real initialized, visible X11 or Win32 Newton GL window and rendered native frame.
    Installed Lab3.1 SimulationContext.has_gui caches the Kit setting; it is not
    the standalone window state. Use the actual active visualizer and pyglet/X11 or Win32.
    """
    import numpy as np
    need(viz in sim.visualizers and type(viz).__name__=="NewtonGLVisualizer"
         and viz._is_initialized and not viz.is_closed and viz.is_running(), "Active initialized Newton GL viewer required")
    need(not viz._runtime_headless and not viz._picking_enabled and viz.rtx_rendering,
         "Non-headless OVRTX view and disabled picking required")
    viewer=viz._viewer; window=viewer.renderer.window
    need(window.context is not None and window.visible and not viewer._headless
         and viewer._has_rendered_frame and viewer._frame_count>start_frame,
         "Visible window and completed native frame required")
    xid=int(getattr(window,"_hwnd",0) or getattr(window,"_window",0) or 0)
    win_backend="x11"
    win_rect=None
    if os.name=="nt":
        win_backend="win32"
        win_rect=_verify_win32_window_visible(xid)
    else:
        need(xid>0 and os.environ.get("DISPLAY"),"Actual X11 window identity required")
        info=subprocess.run(["xwininfo","-id",str(xid)],capture_output=True,text=True,check=True,timeout=5).stdout
        need("Map State: IsViewable" in info,"X11 window is not mapped/viewable")
    need(viewer.show_ui==bool(show_controls) and viewer.gui.show_ui==bool(show_controls)
         and not viewer.gui._loading_splash_active,"Native sidebar or loading overlay differs from selected presentation")
    if not show_controls:
        need(viewer.renderer._workspace_rect is None,"Native scene viewport is not full window")
    rgb=viewer.get_frame(render_ui=bool(show_controls)).numpy()
    need(rgb.ndim==3 and rgb.shape[2]==3 and rgb.dtype==np.uint8
         and min(rgb.shape[:2])>=128 and float(rgb.std())>5 and float(rgb.mean())>5,
         "Actual nonblank displayed native framebuffer required")
    framing=initial_camera_evidence(viewer.camera)
    proof={"backend":type(viz).__name__,"window_backend":win_backend,"x11_window_id":xid,"x11_mapped":True,
           "win32_rect":win_rect,
           "window_caption":str(window.caption),"window_frame_count":int(viewer._frame_count),
           "frame_count_before_updates":int(start_frame),"framebuffer_hw":list(rgb.shape[:2]),
           "framebuffer_mean":float(rgb.mean()),"framebuffer_std":float(rgb.std()),
           "framebuffer_sha256":hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest(),
           "runtime_headless":False,"rtx_rendering":True,"picking_enabled":False,
           "kit_gui_setting":bool(sim.has_gui), "initial_camera":framing,
           "viewer_show_controls":bool(viewer.show_ui),"native_frame_capture_render_ui":bool(show_controls),
           "native_full_window_scene":viewer.renderer._workspace_rect is None,"loading_overlay":False}
    return proof,rgb

def save_rgb_ppm(path, rgb):
    with path.open("xb") as f:
        f.write(f"P6\n{rgb.shape[1]} {rgb.shape[0]}\n255\n".encode("ascii"))
        f.write(rgb.tobytes())
    return digest(path)


def read_sensor_pose(cam):
    import numpy as np
    from bimanual_so101.sim.newton_runtime import _to_numpy
    p,q=cam.get_world_poses(convention="world")
    p,q,k=(_to_numpy(x).astype(float).copy() for x in (p,q,cam.data.intrinsic_matrices))
    need(p.shape==(1,3) and q.shape==(1,4) and k.shape==(1,3,3) and all(np.isfinite(x).all() for x in (p,q,k))
         and abs(np.linalg.norm(q)-1)<.001 and k[0,0,0]>0 and k[0,1,1]>0,"Invalid measured original sensor pose/intrinsics")
    return {"world_position_m":p[0].tolist(),"world_orientation_xyzw":q[0].tolist(),"intrinsics_px":k[0].tolist()}


def same_sensor_pose(a,b):
    import numpy as np
    p=np.asarray(a["world_position_m"]);q=np.asarray(a["world_orientation_xyzw"]);k=np.asarray(a["intrinsics_px"])
    p2=np.asarray(b["world_position_m"]);q2=np.asarray(b["world_orientation_xyzw"]);k2=np.asarray(b["intrinsics_px"])
    return bool(np.linalg.norm(p-p2)<1e-5 and min(np.linalg.norm(q-q2),np.linalg.norm(q+q2))<1e-5 and np.max(np.abs(k-k2))<1e-4)


def verify_same_reset_readback(scene, reset):
    """Read-only native q/qd and object-state proof after the static RGB capture."""
    import numpy as np
    from bimanual_so101.core.task_contract import from_native_arm_state
    from bimanual_so101.sim.newton_runtime import _to_numpy
    la,ra=scene["left_arm"],scene["right_arm"]
    q=from_native_arm_state(_to_numpy(la.data.joint_pos)[0],_to_numpy(ra.data.joint_pos)[0],la.joint_names,ra.joint_names)
    qd=from_native_arm_state(_to_numpy(la.data.joint_vel)[0],_to_numpy(ra.data.joint_vel)[0],la.joint_names,ra.joint_names)
    need(np.max(np.abs(q-np.asarray(reset["actual_q12"])))<1e-5 and np.max(np.abs(qd-np.asarray(reset["actual_qd12"])))<1e-5,
         "Native joint state changed during camera capture")
    origin=_to_numpy(scene.env_origins)[0]
    for name,row in reset["actual_objects"].items():
        obj=scene[name];p=_to_numpy(obj.data.root_link_pose_w)[0].astype(float);p[:3]-=origin
        v=_to_numpy(obj.data.root_com_vel_w)[0].astype(float);e=np.asarray(row["pose_local_xyz_xyzw"])
        need(np.linalg.norm(p[:3]-e[:3])<1e-5 and min(np.linalg.norm(p[3:]-e[3:]),np.linalg.norm(p[3:]+e[3:]))<1e-5
             and np.max(np.abs(v-np.asarray(row["com_velocity"])))<1e-5,"Native object state changed during camera capture: "+name)
    return True


def capture_initial_sensors(sim, scene, out, physics_baseline, original_configs):
    """Same native sensor RGB path as Stage2; advances sampling clock only, not physics."""
    import numpy as np
    from bimanual_so101.sim.newton_runtime import _to_numpy
    cams={n:scene[n] for n in SENSOR_KEYS};poses={n:read_sensor_pose(c) for n,c in cams.items()}
    before={n:int(_to_numpy(c.frame)[0]) for n,c in cams.items()}
    # Positive sampling update is required after camera reset, and force_recompute
    # is the existing Stage2 sensor API. Synchronous original OVRTX only.
    for _ in range(2):
        sim.render()
        for c in cams.values():c.update(dt=.05,force_recompute=True)
        need(sim.get_physics_step_count()==physics_baseline,"Sensor capture advanced physics")
    rows={}
    for name,c in cams.items():
        frame=int(_to_numpy(c.frame)[0]);actual=read_sensor_pose(c)
        need(frame>before[name] and same_sensor_pose(poses[name],actual),"Stale RGB or camera moved during capture: "+name)
        rgb=_to_numpy(c.data.output["rgb"][:1,...,:3])
        need(rgb.shape==(1,*SENSOR_HW,3) and np.isfinite(rgb).all(),"Invalid native sensor RGB shape: "+name)
        if rgb.dtype!=np.uint8:
            need(float(rgb.min())>=0 and float(rgb.max())<=255,"Invalid sensor RGB range")
            rgb=np.clip(rgb*(255.0 if rgb.max()<=1 else 1.0),0,255).astype(np.uint8)
        arr=np.ascontiguousarray(rgb[0])
        need(float(arr.std())>2 and float(arr.mean())>2,"Blank sensor RGB: "+name)
        path=out/(name+".ppm");h=save_rgb_ppm(path,arr)
        rows[name]={"path":path.name,"sha256":h,"pixel_sha256":hashlib.sha256(arr.tobytes()).hexdigest(),
                    "frame_before":before[name],"frame_after":frame,"shape_hw":list(SENSOR_HW),"pose":actual,
                    "configured_sensor":original_configs[name]}
    need(len({r["pixel_sha256"] for r in rows.values()})==3,"Sensor RGB frames not distinct")
    return {"scope":"three original native RGB sensor snapshots, static pre-settle scene only","no_physics_steps":True,
            "same_initial_camera_pose_and_intrinsics":True,"rows":rows}


def select_native_sensor(sim,viz,scene,name,rows,physics_baseline):
    """Use the installed Newton Camera Source chooser, matching exact sensor identity."""
    cam=scene[name];matches=[i for i,v in enumerate(viz._image_views) if v.camera is cam]
    need(len(matches)==1,"Exact scene sensor absent or ambiguous in native selector: "+name)
    selected=matches[0];view=viz._image_views[selected]
    count=int(viz._viewer._frame_count)
    viz._choose_camera_source(selected);sim.render()
    need(viz.current_image_view is view and viz.current_image_view.camera is cam and viz.sensor_view_selected
         and viz._viewer._frame_count>count,"Native requested sensor view not displayed")
    need(sim.get_physics_step_count()==physics_baseline and same_sensor_pose(rows[name]["pose"],read_sensor_pose(cam)),
         "Native sensor selection changed original camera or physics before capture")
    return {"selected_view":name,"native_sensor_prim_path":str(cam.cfg.prim_path),"frame_before":count,
            "frame_after":int(viz._viewer._frame_count),"source_identity_verified":True,
            "pose_unchanged_at_selection":True,"no_physics_steps":True}


def worker(args):
    from bimanual_so101.core.file_lock import default_gpu_lock_path, is_file_locked
    from bimanual_so101.core.ownership import check_canonical_owner_pid
    owner_ok, owner_diag = check_canonical_owner_pid("SO101_OWNER_PID")
    need(owner_ok, f"Canonical owner required: {json.dumps(owner_diag, sort_keys=True)}")
    need(os.environ.get("CUDA_VISIBLE_DEVICES")=="0" and all(os.environ.get(k)=="1" for k in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE")),"Offline owned GPU only")
    if not is_file_locked(default_gpu_lock_path()):
        raise ValueError("GPU lock not held")
    # Rebuild fresh; validate_launch mutates configuration.
    from isaaclab.app import launch_simulation
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext
    require_supported_inspector(args)
    layout=preview_layout(args)
    cfg,kwargs,_=build(args,layout)
    sensor_config=sensor_config_evidence(cfg.scene)
    visibility=configure_storage_visibility(cfg.scene,layout,args.show_storage)
    frames=0
    with launch_simulation(cfg,kwargs):
        sim=SimulationContext(cfg.sim); scene=InteractiveScene(cfg.scene)
        sim.reset()
        baseline=sim.get_physics_step_count()
        reset_evidence=apply_preview_reset(scene,sim,layout)
        reset_evidence["storage_visibility"]=verify_storage_visibility(sim.stage,scene.env_prim_paths[0],visibility)
        if layout.get("source_plan_manifest_sha256"):
            need(not sim.stage.GetPrimAtPath(scene.env_prim_paths[0]+"/DistractorParkPad").IsValid(),"Unexpected native storage in rigid task")
            reset_evidence["no_native_storage_pad"]=True
        if args.task=="multicolor_cube_sort_v1":
            from bimanual_so101.sim.scene_multicolor_sort import verify_native_same_color_materials
            reset_evidence["native_color_assignment"]=verify_native_same_color_materials(sim.stage,scene.env_prim_paths,cfg.bin_colors_rgb)
        need(sim.get_physics_step_count()==baseline,"Preview reset changed physics steps")
        (args.out/"configured_layout_evidence.json").write_text(json.dumps(reset_evidence,indent=2)+"\n")
        # The simulation can exist without a visualizer. Do not treat a generic
        # render update counter or Kit has_gui setting as evidence of a window.
        views=[v for v in sim.visualizers if type(v).__name__=="NewtonGLVisualizer"]
        need(len(views)==1,"Actual native NewtonGLVisualizer not initialized")
        viz=views[0]; configure_viewer_controls(viz._viewer,args.show_controls); start_frame=int(viz._viewer._frame_count)
        start=time.monotonic(); end=start+args.display_seconds; proof=None; sensor_proof=None
        while sim.is_running() and time.monotonic()<end:
            sim.render()
            need(sim.get_physics_step_count()==baseline,"Preview stepped physics")
            frames+=1
            if (proof is None and viz.is_running() and viz._viewer._frame_count>start_frame
                    and not viz._viewer.gui._loading_splash_active):
                proof,rgb=live_window_evidence(sim,viz,start_frame,args.show_controls)
                # Save a single actual window framebuffer (PPM, no extra dependency).
                ppm=args.out/"actual_native_viewer_frame.ppm"
                with ppm.open("xb") as f:
                    f.write(f"P6\n{rgb.shape[1]} {rgb.shape[0]}\n255\n".encode("ascii"))
                    f.write(rgb.tobytes())
                proof["frame_file_sha256"]=digest(ppm)
                proof["configured_layout_evidence_sha256"]=digest(args.out/"configured_layout_evidence.json")
                (args.out/"window_live_evidence.json").write_text(json.dumps(proof,indent=2)+"\n")
                if args.capture_sensors or args.view!="perspective":
                    sensor_proof=capture_initial_sensors(sim,scene,args.out,baseline,sensor_config)
                    sensor_proof["configured_layout_evidence_sha256"]=digest(args.out/"configured_layout_evidence.json")
                    sensor_proof["native_reset_state_unchanged"]=verify_same_reset_readback(scene,reset_evidence)
                    if args.view!="perspective":
                        sensor_proof["native_selection"]=select_native_sensor(sim,viz,scene,args.view,sensor_proof["rows"],baseline)
                    (args.out/"sensor_capture_evidence.json").write_text(json.dumps(sensor_proof,indent=2)+"\n")
                    # Keep the requested view available for the full inspection interval.
                    end=time.monotonic()+args.display_seconds
            time.sleep(.03)
        elapsed=time.monotonic()-start
        need(frames>0 and proof is not None,"No proven actual native GUI framebuffer")
        need(sim.get_physics_step_count()==baseline,"Preview stepped physics after proof")
    (args.out/"preview_worker.json").write_text(json.dumps({"status":"PASS_NATIVE_STATIC_VIEWER_ONLY",
       "render_updates":frames,"physics_steps_after_reset":0,"no_demo_or_dataset":True,
       "actual_display_seconds":elapsed,"live_window_evidence_sha256":digest(args.out/"window_live_evidence.json"),
       "sensor_capture_evidence_sha256":digest(args.out/"sensor_capture_evidence.json") if sensor_proof else None},indent=2)+"\n")
    return 0

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=TASKS,default=TASKS[0])
    p.add_argument("--view",choices=("perspective",*SENSOR_KEYS),default="perspective",help="Initial post-snapshot native Camera Source view; other views imply all three native sensor snapshots")
    p.add_argument("--capture-sensors",action="store_true",help="Save the exact three native 480x480 RGB camera images and measured pose/intrinsics from the static reset")
    p.add_argument("--show-controls",action="store_true",help="Show native Newton controls sidebar in initial window/capture; default full-scene window; H toggles controls")
    p.add_argument("--show-storage",action="store_true",help="Show inactive outside-work-area distractor and storage pad (diagnostic only); default hides only these two authored render prims")
    p.add_argument("--seed",type=int,help="Handover accepted CPU case seed (default 991100); rigid source requires exact reviewed seed")
    p.add_argument("--plan-bundle-dir",type=Path,help="Exact authorized reviewed rigid source bundle (not an arbitrary or generated seed)")
    p.add_argument("--expected-bundle-manifest-sha256",help="Exact external reviewed rigid source manifest SHA")
    p.add_argument("--robot-usd-path",type=Path,required=True)
    p.add_argument("--analytical-usd-path",type=Path,required=True)
    p.add_argument("--analytical-manifest-path",type=Path,required=True)
    p.add_argument("--analytical-manifest-sha256",required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--wall-s",type=int,default=120)
    p.add_argument("--display-seconds",type=int,default=20)
    p.add_argument("--max-total-vram-mib",type=int,default=16384)
    p.add_argument("--max-idle-vram-mib",type=int,choices=(2048,4096,5120),default=4096)
    p.add_argument("--min-admission-ram-gib",type=float,default=24.0)
    p.add_argument("--hard-min-ram-gib",type=float,default=20.0)
    p.add_argument("--execute",action="store_true")
    p.add_argument("--explicit-go",action="store_true")
    p.add_argument("--_worker",action="store_true",help=argparse.SUPPRESS)
    a=p.parse_args()
    require_supported_inspector(a)
    need(60<=a.wall_s<=300 and 5<=a.display_seconds<=120 and a.wall_s>=a.display_seconds+30 and 4096<a.max_total_vram_mib<=28672 and a.max_total_vram_mib>a.max_idle_vram_mib,
         "Bound static viewer duration and total VRAM")
    if a._worker:
        need(a.out and a.out.is_dir(),"Fresh owned preview output")
        return worker(a)
    if not a.execute:
        need(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU preview plan only")
        print(json.dumps(plan(a),indent=2));return 0
    need(a.explicit_go and os.environ.get("CUDA_VISIBLE_DEVICES")=="0" and all(os.environ.get(k)=="1" for k in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE")), "Explicit offline owner GO")
    if os.name != "nt":
        need(os.environ.get("DISPLAY"),"Local X11 graphical desktop required for native proof")
    need(a.out is not None and not a.out.exists(),"Fresh preview output required")
    # Do not import native simulator config in the GPU owner; child owns it.
    from bimanual_so101.sim.gpu_guard import run_owned_gpu_subprocess
    a.out.mkdir(parents=True)
    cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"--_worker",*sys.argv[1:]]
    r=run_owned_gpu_subprocess(cmd,wall_s=a.wall_s,cap_vram_mib=a.max_total_vram_mib,
         max_idle_vram_mib=a.max_idle_vram_mib,min_admission_ram_gib=a.min_admission_ram_gib,hard_min_ram_gib=a.hard_min_ram_gib,
         lock_timeout_s=0,require_idle_release=True,require_offline=True,log_path=a.out/"preview_worker.log")
    f=a.out/"preview_worker.json"
    ok=(r["status"]=="pass" and r["cleanup_completed"] and r["pgid_reaped"] and r["post_idle_verified"] and f.is_file())
    if ok:
        try:
            w=json.loads(f.read_text()); e=a.out/"window_live_evidence.json"; img=a.out/"actual_native_viewer_frame.ppm"
            v=json.loads(e.read_text()); reset_path=a.out/"configured_layout_evidence.json"; reset=json.loads(reset_path.read_text())
            ok=(w["status"]=="PASS_NATIVE_STATIC_VIEWER_ONLY" and w["physics_steps_after_reset"]==0
                and w["no_demo_or_dataset"] and w["live_window_evidence_sha256"]==digest(e)
                and v["frame_file_sha256"]==digest(img) and v["configured_layout_evidence_sha256"]==digest(reset_path)
                and reset["physics_steps_during_layout"]==0 and reset["seeded_handover_layout"]==(a.task=="cube_handover_v1")
                and reset["layout"]["task_id"]==a.task and set(reset["actual_objects"])==set(reset["layout"]["object_poses_local_xyz_xyzw"])
                and reset["storage_visibility"]["verified_usd_visibility_and_collision"]
                and reset["storage_visibility"]["expected_visible"]==storage_visibility_names(reset["layout"],a.show_storage)[0]
                and {n:r["visible"] for n,r in reset["storage_visibility"]["actual"].items()}==storage_visibility_names(reset["layout"],a.show_storage)[0]
                and (a.task=="cube_handover_v1" or (reset["layout"]["seed"]==a.seed and reset["layout"]["source_plan_manifest_sha256"]==(a.expected_bundle_manifest_sha256 if a.plan_bundle_dir is not None else "on_the_fly_cpu_preview")
                    and reset["layout"]["static_preview_drop_clearance_m"]==0 and reset["layout"]["physical_stage1_temporary_drop_clearance_m"]==.015 and reset["no_native_storage_pad"]
                    and (a.task!="multicolor_cube_sort_v1" or bool(reset["native_color_assignment"]))))
                and (a.task!="cube_handover_v1" or (reset["layout"]["seed"]==(991100 if a.seed is None else a.seed)
                    and len(reset["layout"]["active_slots"])==4 and len(reset["layout"]["parked_slots"])==1
                    and set(reset["actual_objects"])==set(reset["layout"]["object_poses_local_xyz_xyzw"])
                    and reset["storage_visibility"]["verified_usd_visibility_and_collision"]
                    and reset["storage_visibility"]["expected_visible"]==storage_visibility_names(reset["layout"],a.show_storage)[0]
                    and {n:v["visible"] for n,v in reset["storage_visibility"]["actual"].items()}==storage_visibility_names(reset["layout"],a.show_storage)[0]
                    and all(v["prim_path"].rsplit("/",1)[-1]==reset["storage_visibility"]["native_prim_leaf_by_scene_key"][n] and v["collision_prims"] for n,v in reset["storage_visibility"]["actual"].items())))
                and v["viewer_show_controls"]==a.show_controls and v["native_frame_capture_render_ui"]==a.show_controls
                and not v["loading_overlay"] and (a.show_controls or v["native_full_window_scene"])
                and v["x11_mapped"] and v["rtx_rendering"]
                and not v["runtime_headless"] and not v["picking_enabled"]
                and v["window_frame_count"]>v["frame_count_before_updates"]
                and len(v["initial_camera"]["native_eye_m"])==3
                and all(abs(p-q)<.001 for p,q in zip(v["initial_camera"]["native_eye_m"],VIEW_EYE))
                and abs(v["initial_camera"]["native_vertical_fov_degrees"]-VIEW_VFOV_DEG)<.1)
            requested=bool(a.capture_sensors or a.view!="perspective")
            sf=a.out/"sensor_capture_evidence.json"
            if requested:
                se=json.loads(sf.read_text());rows=se["rows"]
                ok=ok and w["sensor_capture_evidence_sha256"]==digest(sf) and se["configured_layout_evidence_sha256"]==digest(reset_path)
                ok=ok and se["no_physics_steps"] and se["same_initial_camera_pose_and_intrinsics"] and se["native_reset_state_unchanged"] and set(rows)==set(SENSOR_KEYS)
                ok=ok and len({r["pixel_sha256"] for r in rows.values()})==3 and all(r["path"]==n+".ppm" and r["sha256"]==digest(a.out/r["path"]) and r["shape_hw"]==list(SENSOR_HW) and r["frame_after"]>r["frame_before"] for n,r in rows.items())
                if a.view!="perspective":
                    z=se["native_selection"]
                    ok=ok and z["selected_view"]==a.view and z["source_identity_verified"] and z["pose_unchanged_at_selection"] and z["no_physics_steps"] and z["frame_after"]>z["frame_before"]
            else:ok=ok and not sf.exists() and w["sensor_capture_evidence_sha256"] is None
        except (OSError,ValueError,KeyError,TypeError):
            ok=False
    (a.out/"owner_receipt.json").write_text(json.dumps({"status":"pass" if ok else "HOLD","guard":r,
        "scope":"native static preview only","worker_sha256":digest(f) if f.is_file() else None},indent=2)+"\n")
    return 0 if ok else 4

if __name__ == "__main__":
    raise SystemExit(main())
