from pathlib import Path
import json,sys
import pytest
from bimanual_so101.policies import cosmos_recipe as r

def test_pinned_scope_and_schedule(tmp_path):
    p=r.recipe(); assert p["historical"]["applied"]==32000 and p["historical"]["draws"]==255997
    a=r.argv(tmp_path/"data",tmp_path/"out")
    assert "--steps=64000" in a and "--policy.scheduler_decay_steps=32000" in a
    assert "--peft.r=32" in a and "--peft.lora_alpha=64" in a and "--policy.load_action_modules=false" in a
    assert "--policy.push_to_hub=false" in a and "--trackio.enable=false" in a
    assert r.expected_lr(0)==(0.,0.) and r.expected_lr(500)==(.0005,.00025) and r.expected_lr(32000)==(0.,0.)
    assert not r.check_lr([.0005,.00025],32000)

def test_inventory_rejects_symlink(tmp_path):
    p=tmp_path/"ck";p.mkdir();(p/"f").write_bytes(b"a")
    assert set(r.checkpoint_inventory(p))=={"f"}
    try:
        (p/"link").symlink_to(p/"f")
    except OSError:
        pytest.skip("Symlink creation requires elevated privilege or Developer Mode on Windows")
    with pytest.raises(ValueError):r.checkpoint_inventory(p)

@pytest.mark.train_deps
def test_actual_native_parser_and_sampler(tmp_path,monkeypatch):
    pytest.importorskip("lerobot")
    try:r.native_modules()
    except ValueError:pytest.skip("exact pinned LeRobot installation required")
    from lerobot.configs import parser
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.policies.cosmos3.configuration_cosmos3 import Cosmos3EdgeConfig
    from lerobot.datasets.sampler import EpisodeAwareSampler
    # Capture actual parser config, never enter trainer.
    @parser.wrap()
    def capture(cfg: TrainPipelineConfig):return cfg
    monkeypatch.setattr(sys,"argv",["train",*r.argv(tmp_path/"data",tmp_path/"out")])
    c=capture()
    assert (c.batch_size,c.steps,c.accelerator.gradient_accumulation.steps,c.peft.r,c.peft.lora_alpha)==(4,64000,2,32,64)
    assert c.policy.optimizer_lr==.0005 and c.policy.scheduler_decay_steps==32000 and c.policy.chunk_size==16 and c.ema.sigma_rel==.1
    s=EpisodeAwareSampler([0],[76092],drop_n_last_frames=65,shuffle=True,seed=1000)
    rows=r.ordered_batches(s)
    assert len(s)==76027 and len(rows)==64000 and sum(map(len,rows))==255997 and sum(len(x)==3 for x in rows)==3

def test_no_default_locked40_for_new_checkpoint():
    p=r.recipe();assert p["dev4_seeds"]==[962100,962101,962000,962001]
    assert not set(p["historical"]["native_eval_seeds"]).intersection(p["dev4_seeds"])

def test_historical_teacher_anchor_identity():
    p=r.recipe();rows=p["teacher_anchors"]
    assert len(rows)==12 and len({x["file"] for x in rows})==12
    assert all(len(x["sha256"])==64 for x in rows)
    assert all(not Path(x["anchors_rel"]).is_absolute() for x in rows)
