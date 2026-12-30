#!/usr/bin/env python3
"""CPU-only read-only admission for the exact native handled-box capture exporter."""
import argparse,json,os,sys
from pathlib import Path
from export_handled_box_source import admit

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--capture',type=Path,required=True);p.add_argument('--owner',type=Path,required=True);p.add_argument('--owner-sha',required=True);a=p.parse_args()
 if os.environ.get('CUDA_VISIBLE_DEVICES')!='':p.error('CPU check requires CUDA_VISIBLE_DEVICES empty')
 try:x,_,d,m=admit(a.capture,a.owner,a.owner_sha)
 except (ValueError,RuntimeError,KeyError,OSError) as e:
  print("HOLD: native capture export admission: "+str(e),file=sys.stderr);return 4
 print(json.dumps({'status':'PASS_NATIVE_CAPTURE_EXPORT_ADMISSION_ONLY','rows':len(x['q']),'camera_keys':m['camera_keys'],'source_owner_sha256':a.owner_sha,'no_output_written':True,'no_training_run':True},indent=2));return 0
if __name__=='__main__':raise SystemExit(main())
