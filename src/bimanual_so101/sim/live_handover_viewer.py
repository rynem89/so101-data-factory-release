"""Opt-in dedicated viewport for actual already-guarded Stage1 handover controls."""
from __future__ import annotations
import hashlib,json,math,os,subprocess,time
from pathlib import Path
import numpy as np
EYE=(0.,-.64,.68);TARGET=(0.,-.08,.05);SIZE=(1440,1080)
FOCAL=14.*15.2908/20.955
VFOV=math.degrees(2*math.atan(20.955/(2*14.)))
def need(ok,msg):
    if not ok:raise RuntimeError(msg)

class LiveHandoverViewer:
    """Dedicated viewer only; no actuator/simulator-state writes, no training video."""
    def __init__(self,out:Path):
        self.out=Path(out);self.rows=[];self.frames=[];self.base_steps=None;self.first_wall=None;self.last_frame=None
    def configure(self,cfg,args):
        from isaaclab.visualizers.visualizer_cfg import VisualizerCfg,WindowCfg
        from isaaclab_visualizers.newton import NewtonGLBackendCfg
        need(args=={"headless":True,"visualizer":"none","device":"cuda:0","enable_cameras":False},"exact canonical Stage1 launcher")
        need(not any(hasattr(cfg.scene,c) and getattr(cfg.scene,c) is not None for c in ("overview","left_wrist","right_wrist")),"Stage1 policy cameras must stay disabled")
        cfg.sim.visualizer_cfgs=[VisualizerCfg(backend=NewtonGLBackendCfg(initial_renderer="rtx",rtx_camera=True,enable_picking=False),eye=EYE,lookat=TARGET,focal_length=FOCAL,window=WindowCfg(size=SIZE))]
        # Launcher adds independent viewport camera. Original Stage1 scene,
        # motor/contact/physics configuration and disabled policy cameras persist.
        args.update(headless=False,visualizer="newton_rtx")
    def on_control(self,sim,tick,q):
        q=np.asarray(q,dtype=np.float64)
        need(q.shape==(12,) and np.isfinite(q).all() and tick==len(self.rows),"actual post-guard control sequence")
        step=sim.get_physics_step_count()
        if self.base_steps is None:self.base_steps=step;self.first_wall=time.monotonic()
        need(step==self.base_steps+3*tick,"unexpected physics step cadence before viewer")
        views=[v for v in sim.visualizers if type(v).__name__=="NewtonGLVisualizer"]
        need(len(views)==1,"exact standalone viewer")
        v=views[0];need(v._is_initialized and not v.is_closed and v.is_running() and not v._runtime_headless and not v._picking_enabled and v.rtx_rendering,"active safe RTX viewer")
        sim.render()
        need(sim.get_physics_step_count()==step,"viewer render performed physics step")
        viewer=v._viewer;count=int(viewer._frame_count)
        need(self.last_frame is None or count>self.last_frame,"actual new native frame")
        self.last_frame=count
        if tick==0 or tick%200==0:
            win=viewer.renderer.window;need(win.context is not None and win.visible and not viewer._headless and viewer._has_rendered_frame,"actual visible frame")
            xid=int(win._window);need(xid>0 and os.environ.get("DISPLAY"),"actual X11 viewport")
            out=subprocess.run(["xwininfo","-id",str(xid)],capture_output=True,text=True,check=True,timeout=5).stdout
            need("Map State: IsViewable" in out,"mapped window")
            rgb=viewer.get_frame(render_ui=True).numpy()
            need(rgb.ndim==3 and rgb.dtype==np.uint8 and rgb.shape[2]==3 and min(rgb.shape[:2])>=128 and rgb.std()>5 and rgb.mean()>5,"actual nonblank native frame")
            need(sim.get_physics_step_count()==step,"frame capture changed physics")
            f=self.out/f"actual_viewer_tick_{tick:04d}.ppm"
            with f.open("xb") as h:h.write(f"P6\n{rgb.shape[1]} {rgb.shape[0]}\n255\n".encode());h.write(rgb.tobytes())
            self.frames.append({"tick":tick,"physics_steps":step,"xid":xid,"frame_count":count,"actual_q":q.tolist(),"frame_sha256":hashlib.sha256(f.read_bytes()).hexdigest(),"path":f.name})
        self.rows.append({"tick":tick,"native_physics_steps":step,"render_frame_count":count,"q":q.tolist()})
        # Slow only wall-clock presentation, never change physical step duration.
        target=self.first_wall+(tick+1)/20
        time.sleep(max(0,target-time.monotonic()))
    def finish(self):
        q=np.array([r["q"] for r in self.rows])
        motion=float(np.max(np.abs(q-q[0]))) if len(q) else 0.
        complete=len(self.frames)>=2 and motion>.1 and len({r["frame_sha256"] for r in self.frames})>=2
        p=self.out/"moving_window_evidence.json"
        with p.open("x") as f:json.dump({"schema":"live_guarded_handover_viewer_evidence_v1","camera_only":True,"no_extra_physics_steps":True,"policy_camera_count":0,"control_ticks":len(self.rows),"wall_s":time.monotonic()-self.first_wall if self.first_wall is not None else 0.,"max_measured_joint_motion_rad":motion,"visual_proof_complete":complete,"frames":self.frames,"rows":self.rows},f,indent=2)
