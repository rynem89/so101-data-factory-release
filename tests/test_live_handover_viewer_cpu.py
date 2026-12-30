"""Mocked viewer only, no native physics/model performance claim."""
from types import SimpleNamespace
import json
import numpy as np
import pytest
from bimanual_so101.sim import live_handover_viewer as v
def fixture(monkeypatch):
    monkeypatch.setenv("DISPLAY",":mock");monkeypatch.setattr(v.time,"sleep",lambda x:None);monkeypatch.setattr(v.subprocess,"run",lambda *a,**kw:SimpleNamespace(stdout="Map State: IsViewable"))
    class NewtonGLVisualizer:pass
    n=NewtonGLVisualizer();n._is_initialized=True;n.is_closed=False;n.is_running=lambda:True;n._runtime_headless=False;n._picking_enabled=False;n.rtx_rendering=True
    win=SimpleNamespace(context=object(),visible=True,_window=123)
    vw=SimpleNamespace(renderer=SimpleNamespace(window=win),_headless=False,_has_rendered_frame=True,_frame_count=0)
    vw.get_frame=lambda **kw:SimpleNamespace(numpy=lambda:np.tile(np.arange(128,dtype=np.uint8),(128,1))[:,:,None].repeat(3,axis=2)+vw._frame_count%31)
    n._viewer=vw
    class Sim:
        count=12
        visualizers=[n]
        def get_physics_step_count(self):return self.count
        def render(self):vw._frame_count+=1
    return Sim(),n

def test_viewer_after_guarded_controls_only(tmp_path,monkeypatch):
    sim,n=fixture(monkeypatch);g=v.LiveHandoverViewer(tmp_path)
    for tick in range(201):
        sim.count=12+3*tick;g.on_control(sim,tick,np.full(12,tick*.001))
    g.finish();x=json.loads((tmp_path/"moving_window_evidence.json").read_text())
    assert x["control_ticks"]==201 and x["visual_proof_complete"] and x["max_measured_joint_motion_rad"]==.2 and len(x["frames"])==2

def test_no_extra_physics_and_bad_viewer_rejected(tmp_path,monkeypatch):
    sim,n=fixture(monkeypatch);g=v.LiveHandoverViewer(tmp_path)
    def render():sim.count+=1
    sim.render=render
    with pytest.raises(RuntimeError,match="physics step"):g.on_control(sim,0,np.zeros(12))
    sim,n=fixture(monkeypatch);g=v.LiveHandoverViewer(tmp_path);n._picking_enabled=True
    with pytest.raises(RuntimeError,match="safe RTX"):g.on_control(sim,0,np.zeros(12))

def test_incomplete_window_preserved_not_pass(tmp_path):
    g=v.LiveHandoverViewer(tmp_path);g.finish()
    x=json.loads((tmp_path/"moving_window_evidence.json").read_text());assert not x["visual_proof_complete"]
