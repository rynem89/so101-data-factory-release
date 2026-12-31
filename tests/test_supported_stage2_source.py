"""Portable CPU contracts + opt-in exact private evidence; no raw fixture in source."""
import copy,json,os,tempfile,unittest
from pathlib import Path
from bimanual_so101.factory.tasks.supported_three.stage2_admission import *
from bimanual_so101.factory.profiles import validate_stage1_cert_gate
from bimanual_so101.data.batched_factory import extract_stage2_task_episode_export_bundle
class Portable(unittest.TestCase):
 def test_missing_proof_fails(self):
  with self.assertRaises(ValueError):verify_source(None,None,None,None)
  with self.assertRaises(ValueError):verify_record({},None,{})
 def test_schema_digest_and_paths(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'proof.json';p.write_text('{}')
   with self.assertRaises(ValueError):load_proof(p,'0'*64)
   with self.assertRaises(ValueError):load_proof(p,sha(p))
   p.write_text('{"schema":1,"schema":2}')
   with self.assertRaises(ValueError):strict_json(p,sha(p))
   with self.assertRaises(ValueError):relative_file(Path(t),'../file')
   link=Path(t)/'link'
   try:
       link.symlink_to(p)
   except OSError:
       self.skipTest("Symlink creation requires elevated privilege or Developer Mode on Windows")
   with self.assertRaises(ValueError):file_path(link)
@unittest.skipUnless(all(os.environ.get(k) for k in ('SO101_HARD3_TEST_PROOF','SO101_HARD3_TEST_PROOF_SHA','SO101_HARD3_TEST_ASSET_ROOT')),'optional actual external physical evidence absent')
class Actual(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.p=Path(os.environ['SO101_HARD3_TEST_PROOF']);cls.ref=load_proof(cls.p,os.environ['SO101_HARD3_TEST_PROOF_SHA']);cls.d=strict_json(cls.p,cls.ref['sha256'])
  cls.ctx=verify_source(cls.d['receipt'],cls.d['owner'],cls.d['receipt_sha256'],cls.ref)
 def records(self):
  row,=self.ctx.accepted.values();rec,=self.ctx.records.values();return {**row,**rec},row['evaluator_summary']
 def test_actual_generic_and_meta(self):
  a=Path(os.environ['SO101_HARD3_TEST_ASSET_ROOT']);d=self.d
  r=validate_stage1_cert_gate(d['receipt'],expected_task_id=TASK,expected_receipt_sha256=d['receipt_sha256'],owner_receipt_path=d['owner'],supported_source_proof=self.ref,robot_usd_path=a/'source_physx_native_hulls_GEOMETRY_ONLY.usd',require_robot_usd_sha=True,require_owner_provenance=True,expected_motor_profile='ov_physx_fallback',expected_profile_id='canonical_n1',expected_environment_profile='m16_hybrid_legacy_overhead_v1')
  self.assertTrue(r['ready_for_stage2_render'])
  x=extract_stage2_task_episode_export_bundle(TASK,r['certified_records'][0],r['ledger'][0],receipt_dir=Path(d['receipt']).parent,scene_provenance=r['provenance'],supported_source_context=self.ctx)
  self.assertIn('shared staging region',x['task_prompt']);m=x['task_metadata'];self.assertFalse(m['stage2_export_qualified']);self.assertEqual(m['supported_boundary_ticks'],[571,1371,1537])
 def test_corrupt_boundary_suffix_history(self):
  r,s=self.records()
  for k,v in [('supported_boundaries',[571,1372,1537]),('supported_suffix_hashes',['0'*64]*3),('supported_support_frames_sha256','0'*64),('cert_npz_sha256','0'*64),('task_id','cooperative_stack_bimanual_v1')]:
   b=copy.deepcopy(r);b[k]=v
   with self.assertRaises(ValueError):verify_record(b,s,self.ctx)
  b=copy.deepcopy(s);b['supported_transfer_replan']['actual_dwell_s']=0.
  with self.assertRaises(ValueError):verify_record(r,b,self.ctx)
 def test_independently_rehashed_altered_proof_still_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'changed.json'
   for k,v in [('owner_sha256','0'*64),('source_manifest_sha256','0'*64),('plan_bundle_manifest_sha256','0'*64),('plan_bundle_dir',str(Path(self.d['plan_bundle_dir']).parent))]:
    b=copy.deepcopy(self.d);b[k]=v;p.write_text(json.dumps(b));ref=load_proof(p,sha(p))
    with self.assertRaises(ValueError):verify_source(self.d['receipt'],self.d['owner'],self.d['receipt_sha256'],ref)
  with self.assertRaises(ValueError):verify_source(self.d['receipt'],self.d['owner'],'0'*64,self.ref)
if __name__=='__main__':unittest.main()
