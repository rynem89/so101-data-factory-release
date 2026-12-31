"""CPU-only regression for the real Torch Hub cache path and derivative integrity CLI."""
import hashlib
import importlib.util
from pathlib import Path
import pytest
from bimanual_so101.policies import act_milestone as act


@pytest.mark.sim_deps
def test_explicit_verified_copy_cannot_replace_actual_torch_hub_cache(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    monkeypatch.setattr(torch.hub, '_hub_dir', None)
    monkeypatch.setenv('TORCH_HOME', str(tmp_path/'torch'))
    raw=b'synthetic fixture, not model weights';digest=hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(act,'RESNET18_SHA256',digest)
    explicit=tmp_path/act.RESNET18_FILENAME;explicit.write_bytes(raw)
    actual=Path(torch.hub.get_dir())/'checkpoints'/act.RESNET18_FILENAME
    assert actual==tmp_path/'torch'/'hub'/'checkpoints'/act.RESNET18_FILENAME
    with pytest.raises(ValueError,match='native Torch hub cache missing'):act.verify_native_resnet18_backbone_cache(explicit)
    actual.parent.mkdir(parents=True);actual.write_bytes(b'wrong')
    with pytest.raises(ValueError,match='Native Torch hub ResNet18 SHA mismatch'):act.verify_native_resnet18_backbone_cache(explicit)
    actual.write_bytes(raw)
    assert act.verify_native_resnet18_backbone_cache(explicit)==digest
    assert act.verify_native_resnet18_backbone_cache()==digest


def test_derivative_hash_is_required_and_checked_before_dataset_read(tmp_path):
    path=Path(__file__).resolve().parents[1]/'scripts'/'verify_dataset.py'
    spec=importlib.util.spec_from_file_location('vd_test',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    manifest=tmp_path/'manifest.json';manifest.write_text('{}')
    with pytest.raises(SystemExit,match='2'):m.main(['--dataset-dir',str(tmp_path/'missing'),'--sha256-manifest',str(manifest)])
    with pytest.raises(SystemExit,match='2'):m.main(['--dataset-dir',str(tmp_path/'missing'),'--sha256-manifest',str(manifest),'--expected-manifest-sha256','0'*64])
