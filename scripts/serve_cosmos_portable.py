#!/usr/bin/env python3
"""Owner-local native Cosmos3 PolicyWire endpoint on loopback, no sibling runtime."""
import argparse,json,os
from pathlib import Path
from bimanual_so101.policies.cosmos_portable import CosmosBackend
from bimanual_so101.policies.policy_wire import PolicyWireServer
from bimanual_so101.policies import cosmos_recipe as r

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--policy-path",type=Path,required=True);p.add_argument("--subfolder");p.add_argument("--hub-cache",type=Path,required=True);p.add_argument("--host",default="127.0.0.1");p.add_argument("--port",type=int,default=5557);p.add_argument("--flow-seed",type=int,default=0);p.add_argument("--expected-manifest-sha",required=True);p.add_argument("--execution-horizon",type=int,default=8);p.add_argument("--device",default="cuda:0");p.add_argument("--dtype",default="bfloat16")
    x=p.parse_args();r.require(x.host=="127.0.0.1" and x.flow_seed==0 and x.execution_horizon==8 and x.dtype=="bfloat16" and x.device=="cuda:0","fixed local serving contract")
    b=(x.policy_path/x.subfolder) if x.subfolder else x.policy_path
    from bimanual_so101.policies.cosmos_portable import verify_bundle
    import hashlib
    files=verify_bundle(b)
    r.require(hashlib.sha256(json.dumps(files,sort_keys=True,separators=(",",":")).encode()).hexdigest()==x.expected_manifest_sha,"exact qualified EMA")
    backend=CosmosBackend(b,x.hub_cache,x.device,flow_seed=x.flow_seed,manifest=files)
    srv=PolicyWireServer(backend=backend,host=x.host,port=x.port)
    print(json.dumps({"status":"READY","host":srv.host,"port":srv.bound_port,"native_load":backend.load_proof}),flush=True)
    try:srv.serve_forever()
    finally:srv.close()
    return 0
if __name__=="__main__":raise SystemExit(main())
