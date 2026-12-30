#!/usr/bin/env python3
"""Prepare a private centered-forward source bundle from authorized exact local inputs."""
import argparse,json
from pathlib import Path
from bimanual_so101.factory.handled_box.bundle import prepare_bundle
p=argparse.ArgumentParser(description=__doc__)
for n in ('asset-dir','reset','plan','prior-native-receipt','prior-owner-receipt','prior-export-receipt','prior-static-dir','out'):p.add_argument('--'+n,type=Path,required=True)
a=p.parse_args();f={'Box.usda':a.asset_dir/'Box.usda','Nut.usda':a.asset_dir/'Nut.usda','Shelf.usda':a.asset_dir/'Shelf.usda','asset_manifest.json':a.asset_dir/'manifest.json','reset.json':a.reset,'plan.npz':a.plan,'prior_native_receipt.json':a.prior_native_receipt,'prior_owner_receipt.json':a.prior_owner_receipt,'prior_export_receipt.json':a.prior_export_receipt}
for key,name in [('owner','owner_receipt.json'),('sensor','sensor_capture_evidence.json'),('worker','preview_worker.json'),('window','window_live_evidence.json'),('layout','configured_layout_evidence.json')]:f['prior_static_'+key+'_receipt.json']=a.prior_static_dir/name
s=prepare_bundle(a.out,f);print(json.dumps({'status':'CPU_EXACT_LOCAL_SOURCE_VERIFIED','source':str(s.root),**s.verify_reference()}))
