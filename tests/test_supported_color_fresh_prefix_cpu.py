"""Actual external CPU plans only, with prospective Stage1 scope and no Stage2 admission."""
import json,os
from pathlib import Path
import numpy as np
import pytest
from bimanual_so101.data.multicolor_relay_runtime import Relay,verify_reviewed_prefix
from bimanual_so101.factory.tasks.multicolor_stage2_admission import EXACT
from bimanual_so101.factory.stage_bridge import load_and_verify_plan_bundles

def get_case(env):
    v=os.environ.get(env)
    if not v: pytest.skip("external reviewed source not supplied")
    p=Path(v)
    d=load_and_verify_plan_bundles(p,expected_task_id="multicolor_cube_sort_v1",expected_num_cert_envs=1)
    return d["planned_cases"][0],d["bundle_manifest_sha256"]

def test_prospective_prefix_and_legacy_exact():
    ref=os.environ.get("SO101_TEST_SORT_REFERENCE")
    if not ref:pytest.skip("external reviewed reference not supplied")
    for env,seed,cut in (("SO101_TEST_SORT_PLAN",993826,554),("SO101_TEST_SORT_FRESH_PLAN",996800,547)):
        c,h=get_case(env); plan,source,n=verify_reviewed_prefix(c,h)
        assert plan["seed"]==seed and n==cut
        assert plan["phase_events"]["lifted_GreenCube"]==cut-1
        r=Relay(c,source,ref)
        assert np.array_equal(r.initial_prefix(source),source[:cut])
        assert not r.diagnostic["stage2_admitted"] and not r.terminal()
        assert np.array_equal(r.initial_prefix(source)[-1],source[cut-1])

def test_manifest_and_tape_and_seed_fail_closed():
    c,h=get_case("SO101_TEST_SORT_FRESH_PLAN")
    _,a,_=verify_reviewed_prefix(c,h)
    for changed,digest,tape in ((c,"f"*64,a),({**c,"seed":993826},h,a),({**c,"seed":996803},h,a),(c,h,a[:-1]),(c,h,a+1e-4)):
        with pytest.raises(ValueError):verify_reviewed_prefix(changed,digest,tape)
    assert EXACT["receipt_sha256"]=="2c0de8ffbaeb1c0be1b5e2d152746e29a591de7a399425c7f26a38fdee822fc0"

def test_tampered_event_resigned_case_rejected(tmp_path):
    c,h=get_case("SO101_TEST_SORT_FRESH_PLAN")
    p=tmp_path/"tampered.json"
    d=json.loads(Path(c["json_path"]).read_text());d["phase_events"]["lifted_GreenCube"]+=1;p.write_text(json.dumps(d))
    with pytest.raises(ValueError):verify_reviewed_prefix({**c,"json_path":str(p)},h)
