import importlib.util,json
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
s=importlib.util.spec_from_file_location("plan_factory_profile",ROOT/"scripts/plan_factory_profile.py")
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def test_concrete_profiles_plan_argv():
    for f in (ROOT/"configs/data_factory_profiles").glob("*.json"):
        p=json.loads(f.read_text());args=m.argv(p)
        assert args[args.index("--mode")+1]=="plan_only"
        assert "--execute" not in args and "--explicit-go" not in args
        assert args[args.index("--num-cert-envs")+1]==str(p["num_cert_envs"])
@pytest.mark.parametrize("k,v",[("renderer","newton_optix"),("resolution_hw",[128,128]),("physics_backend","newton_mjwarp"),("task","anything"),("num_render_envs",32),("cpu_workers",True),("max_total_vram_mib",0),("max_idle_vram_mib",6000),("categories",["cat1_normal","cat1_normal"])])
def test_unqualified_profile_rejects(k,v):
    p=json.loads((ROOT/"configs/data_factory_profiles/canonical_n1.json").read_text());p[k]=v
    with pytest.raises(ValueError):m.argv(p)
