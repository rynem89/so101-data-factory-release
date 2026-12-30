"""Exact explicit external dependency and tightly scoped provenance scan tests."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest

ROOT=Path(__file__).resolve().parents[1]
def mod(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def test_exact_external_provenance_exception_never_generalizes():
    a=mod('audit_release_readiness');rel=Path('configs/cosmos_rank32_clean100.json');content=(ROOT/rel).read_text();name='so101_'+'newton_lab'
    assert a.is_exact_external_cosmos_provenance(rel,content,name)
    assert not a.is_exact_external_cosmos_provenance(rel,content+' ',name)
    assert not a.is_exact_external_cosmos_provenance(Path('unrelated.json'),content,name)
    assert not a.is_exact_external_cosmos_provenance(rel,content,'other')

def test_stock_server_explicit_path_sha_and_gate_resolution(tmp_path,monkeypatch):
    q=mod('qualify_cosmos_checkpoint');native=tmp_path/'native';native.mkdir();learned=tmp_path/'provided';stock=learned/'scripts/serve_lerobot_policy.py';stock.parent.mkdir(parents=True);stock.write_bytes(b'CPU fixture');same=tmp_path/'samebytes.py';same.write_bytes(stock.read_bytes());wrong=tmp_path/'bad.py';wrong.write_bytes(b'wrong')
    monkeypatch.setattr(q.r,'recipe',lambda:{'external_native_sources':{},'external_stock_server_sha256':q.r.sha(stock)})
    monkeypatch.setattr(q,'gate_module',lambda path:SimpleNamespace(LEARNED_ROOT=learned))
    assert q.external(native,stock)==stock.resolve()
    with pytest.raises(ValueError,match='not the exact path'):q.external(native,same)
    with pytest.raises(ValueError,match='stock server required'):q.external(native,wrong)
