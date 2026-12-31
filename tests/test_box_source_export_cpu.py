import json
import pytest
from bimanual_so101.data.box_source_export import check_export
from bimanual_so101.data.dataset_manifest import sha

def test_trusted_receipt_required(tmp_path):
    p=tmp_path/'source_export_receipt.json';p.write_text('{}')
    with pytest.raises(ValueError,match='trusted source export'):
        check_export(tmp_path,'0'*64,'0'*64)

def test_full_coverage_before_scope(tmp_path):
    p=tmp_path/'source_export_receipt.json';p.write_text(json.dumps({'files':{}}))
    (tmp_path/'unexpected').write_text('tampered')
    with pytest.raises(ValueError,match='complete exact source'):
        check_export(tmp_path,sha(p),'0'*64)

def test_symlink_refused(tmp_path):
    p=tmp_path/'source_export_receipt.json';p.write_text(json.dumps({'files':{}}))
    try:
        (tmp_path/'alias').symlink_to(p)
    except OSError:
        pytest.skip("Symlink creation requires elevated privilege or Developer Mode on Windows")
    with pytest.raises(ValueError,match='symlink'):
        check_export(tmp_path,sha(p),'0'*64)

def test_scope_never_accepts_generic_stage2(tmp_path):
    p=tmp_path/'source_export_receipt.json';p.write_text(json.dumps({'files':{},'status':'PASS_STAGE2'}))
    with pytest.raises(ValueError,match='exact box export scope'):
        check_export(tmp_path,sha(p),'0'*64)
