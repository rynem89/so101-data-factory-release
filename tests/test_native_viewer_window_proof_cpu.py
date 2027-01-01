"""Test the strict evidence predicate using explicit mocked native window objects.
Actual native graphical evidence requires a separate guarded GPU run.
"""
import importlib.util
import pathlib
import types
import numpy as np
import pytest
P=pathlib.Path(__file__).resolve().parents[1]/"scripts/preview_native_scene.py"
S=importlib.util.spec_from_file_location("preview_native_scene",P)
m=importlib.util.module_from_spec(S);S.loader.exec_module(m)
N=types.SimpleNamespace
def fixture(monkeypatch):
    monkeypatch.setenv("DISPLAY",":mock")
    monkeypatch.setattr(m.subprocess,"run",lambda *a,**kw:N(stdout="Map State: IsViewable"))
    monkeypatch.setattr(m,"_verify_win32_window_visible",lambda hwnd: {"hwnd": int(hwnd), "visible": True, "left": 0, "top": 0, "right": 1280, "bottom": 720})
    class NewtonGLVisualizer:
        pass
    viz=NewtonGLVisualizer();viz._is_initialized=True;viz.is_closed=False;viz.is_running=lambda:True
    viz._runtime_headless=False;viz._picking_enabled=False;viz.rtx_rendering=True
    w=N(context=object(),visible=True,_window=1234,caption="Newton mock")
    a=np.tile(np.arange(160,dtype=np.uint8),(160,1));rgb=np.repeat(a[:,:,None],3,axis=2)
    v=np.asarray(m.VIEW_TARGET)-np.asarray(m.VIEW_EYE);v=v/np.linalg.norm(v)
    camera=N(pos=m.VIEW_EYE,get_front=lambda:v,fov=m.VIEW_VFOV_DEG)
    viz._viewer=N(camera=camera,renderer=N(window=w,_workspace_rect=None),show_ui=False,gui=N(show_ui=False,_loading_splash_active=False),_headless=False,_has_rendered_frame=True,
                  _frame_count=3,get_frame=lambda **kw:N(numpy=lambda:rgb))
    return N(visualizers=[viz],has_gui=False),viz,w
def test_kit_false_does_not_imply_standalone_absent(monkeypatch):
    sim,viz,w=fixture(monkeypatch);proof,rgb=m.live_window_evidence(sim,viz,0)
    assert proof["kit_gui_setting"] is False and proof["x11_mapped"] and proof["window_frame_count"]==3
    assert rgb.shape==(160,160,3)
@pytest.mark.parametrize("mode",["no_view","headless","hidden","unmapped","no_frame","blank","no_rtx","picking","sidebar","loading","workspace"])
def test_false_gui_rejected(monkeypatch,mode):
    sim,viz,w=fixture(monkeypatch)
    if mode=="no_view":sim.visualizers=[]
    elif mode=="headless":viz._runtime_headless=True
    elif mode=="hidden":w.visible=False
    elif mode=="unmapped":
        monkeypatch.setattr(m.subprocess,"run",lambda *a,**kw:N(stdout="Map State: IsUnMapped"))
        monkeypatch.setattr(m,"_verify_win32_window_visible",lambda _hwnd: (_ for _ in ()).throw(ValueError("Window not visible")))
    elif mode=="no_frame":viz._viewer._frame_count=0
    elif mode=="blank":viz._viewer.get_frame=lambda **kw:N(numpy=lambda:np.zeros((160,160,3),np.uint8))
    elif mode=="no_rtx":viz.rtx_rendering=False
    elif mode=="picking":viz._picking_enabled=True
    elif mode=="sidebar":viz._viewer.show_ui=True
    elif mode=="loading":viz._viewer.gui._loading_splash_active=True
    elif mode=="workspace":viz._viewer.renderer._workspace_rect=(0,0,128,128)
    with pytest.raises(ValueError):m.live_window_evidence(sim,viz,0)


@pytest.mark.parametrize("mode",["far","wrong_direction","wrong_fov"])
def test_wrong_initial_framing_rejected(monkeypatch,mode):
    sim,viz,w=fixture(monkeypatch); camera=viz._viewer.camera
    if mode=="far":camera.pos=(4.,-4.,3.)
    elif mode=="wrong_direction":camera.get_front=lambda:np.array([0.,0.,-1.])
    elif mode=="wrong_fov":camera.fov=30.
    with pytest.raises(ValueError):m.live_window_evidence(sim,viz,0)

def test_actual_tabletop_projection_cpu():
    """Analytic projection, not a claim about rendered pixels or occlusion."""
    from bimanual_so101.core.geometry import TABLE_SIZE_M,TABLE_POS_M,LEFT_BASE_M,RIGHT_BASE_M
    eye=np.array(m.VIEW_EYE);target=np.array(m.VIEW_TARGET)
    f=target-eye; f/=np.linalg.norm(f)
    r=np.cross(f,[0,0,1]);r/=np.linalg.norm(r);u=np.cross(r,f)
    t=np.tan(np.radians(m.VIEW_VFOV_DEG/2))
    aspect=m.VIEW_SIZE[0]/m.VIEW_SIZE[1]
    x,y,z=TABLE_POS_M;a,b,c=np.asarray(TABLE_SIZE_M)/2
    points=np.array([[x+i*a,y+j*b,z+c] for i in [-1,1] for j in [-1,1]] + [LEFT_BASE_M,RIGHT_BASE_M])
    d=points-eye;depth=d@f
    px=d@r/(depth*t*aspect);py=d@u/(depth*t)
    assert np.all(depth>0) and max(abs(px))<.94 and max(abs(py))<.94
    assert np.ptp(px[:4])>1.6 and np.ptp(py[:4])>.8


def test_actual_handover_layout_uses_cpu_planner_and_real_reset_positions():
    args=N(task="cube_handover_v1",seed=991100);layout=m.preview_layout(args)
    assert layout["cpu_gates_passed"] and layout["attempts_used"]==1
    assert len(layout["active_slots"])==4 and len(layout["parked_slots"])==1
    assert len(layout["object_poses_local_xyz_xyzw"])==6
    for name in layout["active_slots"]:
        x,y,z=layout["object_poses_local_xyz_xyzw"][name][:3]
        assert -.6<x<.6 and -.4<y<.4 and z>0
    assert layout["object_poses_local_xyz_xyzw"][layout["parked_slots"][0]][0]>1.0
    assert layout["not_physically_settled_or_certified"]
    assert layout==m.preview_layout(args)

def test_seed_only_supported_for_handover():
    layout=m.preview_layout(N(task="cooperative_stack_bimanual_v1",seed=991050))
    assert layout["task_id"]=="cooperative_stack_bimanual_v1" and layout["seed"]==991050
    assert layout["source_plan_manifest_sha256"]=="on_the_fly_cpu_preview"
    with pytest.raises(ValueError,match="Valid nonnegative"):m.preview_layout(N(task="cooperative_stack_bimanual_v1",seed=-1))

@pytest.mark.parametrize("fail", [None,"object_pose","physics"])
@pytest.mark.sim_deps
def test_actual_reset_adapter_with_cpu_writer_fixture(fail):
    import torch
    from bimanual_so101.core.task_contract import NATIVE_ARM_JOINT_NAMES
    class Arm:
        def __init__(self):
            self.joint_names=tuple(reversed(NATIVE_ARM_JOINT_NAMES))
            self.data=N()
            self.actuators=N(target_command=N(set_position_index=lambda **kw:None))
        def write_joint_state_to_sim(self,q,qd):
            self.data.joint_pos=q;self.data.joint_vel=qd
    class Obj:
        def __init__(self):self.data=N()
        def write_root_link_pose_to_sim(self,p):
            self.data.root_link_pose_w=p.clone()
        def write_root_com_velocity_to_sim(self,v):
            self.data.root_com_vel_w=v.clone()
    class Scene(dict):
        device="cpu";env_origins=torch.tensor([[.1,.2,.0]])
        def write_data_to_sim(self):
            if fail=="object_pose":self["cube"].data.root_link_pose_w[0,0]+=.02
    class Sim:
        steps=0
        def get_physics_step_count(self):return self.steps
        def forward(self):
            if fail=="physics":self.steps+=1
    layout={"home_q12":[.1*i for i in range(12)],"object_poses_local_xyz_xyzw":{"cube":[-.34,-.04,.025,0,0,0,1]}}
    scene=Scene(left_arm=Arm(),right_arm=Arm(),cube=Obj())
    if fail:
        with pytest.raises(ValueError):m.apply_preview_reset(scene,Sim(),layout)
    else:
        r=m.apply_preview_reset(scene,Sim(),layout)
        assert r["physics_steps_during_layout"]==0 and r["seeded_handover_layout"]
        assert np.allclose(r["actual_q12"],layout["home_q12"],atol=1e-6)
        assert np.allclose(r["actual_objects"]["cube"]["pose_local_xyz_xyzw"],layout["object_poses_local_xyz_xyzw"]["cube"],atol=1e-6)
        assert m.verify_same_reset_readback(scene,r)
        scene["cube"].data.root_link_pose_w[0,0]+=.03
        with pytest.raises(ValueError):m.verify_same_reset_readback(scene,r)


@pytest.mark.sim_deps
def test_workspace_only_visibility_uses_exact_actual_slot_and_keeps_colliders():
    from pxr import Usd,UsdGeom,UsdPhysics
    from bimanual_so101.core.cluttered_room_dr import PARK_PAD_NAME
    layout=m.preview_layout(N(task="cube_handover_v1",seed=991100))
    expected,profile=m.storage_visibility_names(layout)
    assert profile=="workspace_only_render"
    assert {n for n,v in expected.items() if not v}=={PARK_PAD_NAME,*layout["parked_slots"]}
    assert all(expected[n] for n in ("cube",*layout["active_slots"]))
    cfg=N(**{n:N(prim_path="{ENV_REGEX_NS}/"+("Cube" if n=="cube" else n),spawn=N(visible=True,collision_props=N(collision_enabled=True))) for n in expected})
    evidence=m.configure_storage_visibility(cfg,layout)
    assert all(getattr(cfg,n).spawn.visible==v and getattr(cfg,n).spawn.collision_props.collision_enabled for n,v in expected.items())
    stage=Usd.Stage.CreateInMemory()
    for n,v in expected.items():
        prim=UsdGeom.Xform.Define(stage,"/World/env_0/"+evidence["native_prim_leaf_by_scene_key"][n]).GetPrim()
        cube=UsdGeom.Cube.Define(stage,str(prim.GetPath())+"/Mesh").GetPrim()
        UsdPhysics.CollisionAPI.Apply(cube).CreateCollisionEnabledAttr(True)
        if not v:UsdGeom.Imageable(prim).MakeInvisible()
    actual=m.verify_storage_visibility(stage,"/World/env_0",evidence)
    assert actual["verified_usd_visibility_and_collision"]
    assert actual["actual"]["cube"]["prim_path"]=="/World/env_0/Cube"
    assert not stage.GetPrimAtPath("/World/env_0/cube").IsValid()
    assert {n:v["visible"] for n,v in actual["actual"].items()}==expected
    parked=layout["parked_slots"][0]
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/env_0/"+parked)).MakeVisible()
    with pytest.raises(ValueError):m.verify_storage_visibility(stage,"/World/env_0",evidence)
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/env_0/"+parked)).MakeInvisible()
    UsdPhysics.CollisionAPI(stage.GetPrimAtPath("/World/env_0/"+parked+"/Mesh")).GetCollisionEnabledAttr().Set(False)
    with pytest.raises(ValueError):m.verify_storage_visibility(stage,"/World/env_0",evidence)
    assert all(m.storage_visibility_names(layout,True)[0].values())
    assert m.storage_visibility_names(None)==({}, "nominal_unchanged")


def test_native_frame_capture_scene_only_and_control_opt_in(monkeypatch):
    sim,viz,_=fixture(monkeypatch); viewer=viz._viewer; captured=[]
    rgb=viewer.get_frame().numpy()
    viewer.get_frame=lambda **kw:(captured.append(kw) or N(numpy=lambda:rgb))
    viewer._display_options_user={}
    class Gui:
        _loading_splash_active=False
        @property
        def show_ui(self): return viewer.show_ui
    viewer.gui=Gui()
    m.configure_viewer_controls(viewer,False)
    proof,_=m.live_window_evidence(sim,viz,0)
    assert proof["native_full_window_scene"] and not proof["viewer_show_controls"] and captured[-1]=={"render_ui":False}
    m.configure_viewer_controls(viewer,True)
    proof,_=m.live_window_evidence(sim,viz,0,True)
    assert proof["viewer_show_controls"] and captured[-1]=={"render_ui":True}
    assert viewer._display_options_user["show_ui"] is True


@pytest.mark.sim_deps
def test_sensor_snapshot_native_api_contract_cpu(tmp_path):
    class Cam:
        def __init__(self,i):
            self.frame=np.array([2]);self.cfg=N(prim_path=f"/World/Cam{i}")
            self.data=N(intrinsic_matrices=np.array([[[350.,0,240],[0,350,240],[0,0,1.]]]),
                        output={"rgb":np.repeat(np.tile(np.arange(480,dtype=np.uint16)%150+20+i*20,(480,1))[None,:,:,None],3,axis=3).astype(np.uint8)})
        def get_world_poses(self,convention):
            assert convention=="world";return np.array([[0.,0.,.1]]),np.array([[0.,0.,0.,1.]])
        def update(self,dt,force_recompute):
            assert dt==.05 and force_recompute;self.frame+=1
    scene={n:Cam(i) for i,n in enumerate(m.SENSOR_KEYS)}
    sim=N(render=lambda:None,get_physics_step_count=lambda:0)
    rows=m.capture_initial_sensors(sim,scene,tmp_path,0,{n:{} for n in scene})["rows"]
    assert set(rows)==set(m.SENSOR_KEYS)
    for name,row in rows.items():
        assert row["frame_after"]==4 and row["frame_before"]==2 and row["shape_hw"]==[480,480]
        assert row["sha256"]==m.digest(tmp_path/(name+".ppm"))
    views=[N(camera=c) for c in scene.values()]
    viz=N(_image_views=views,_viewer=N(_frame_count=5),sensor_view_selected=True,current_image_view=None)
    def choose(i):viz.current_image_view=views[i]
    viz._choose_camera_source=choose
    def render():viz._viewer._frame_count+=1
    sim.render=render
    result=m.select_native_sensor(sim,viz,scene,"left_wrist",rows,0)
    assert result["source_identity_verified"] and result["pose_unchanged_at_selection"] and result["frame_after"]==6
    viz._image_views.append(views[1])
    with pytest.raises(ValueError):m.select_native_sensor(sim,viz,scene,"left_wrist",rows,0)


def test_other_task_sensor_inspection_fails_closed():
    for task in ("cube_handover_v1","cooperative_stack_bimanual_v1","multicolor_cube_sort_v1"):
        m.require_supported_inspector(N(task=task))
    with pytest.raises(ValueError,match="Unsupported native static viewer task"):m.require_supported_inspector(N(task="loaded_box_transfer"))


def test_rigid_source_inspection_admission_and_visibility():
    for task,(seed,pin) in m.REVIEWED_RIGID_PREVIEW.items():
        args=N(task=task,seed=seed,plan_bundle_dir=pathlib.Path("/authorized/bundle"),expected_bundle_manifest_sha256=pin,show_storage=False)
        m.require_supported_inspector(args)
        bad_storage=N(**vars(args));bad_storage.show_storage=True
        with pytest.raises(ValueError):m.require_supported_inspector(bad_storage)
        bad_pin=N(**vars(args));bad_pin.plan_bundle_dir=None
        with pytest.raises(ValueError):m.require_supported_inspector(bad_pin)
    layout={"source_plan_manifest_sha256":"a"*64,"object_poses_local_xyz_xyzw":{"one":[0]*7,"two":[0]*7}}
    assert m.storage_visibility_names(layout)==({"one":True,"two":True},"all_source_rigid_objects_visible")
