"""A new reader worktree must retain every old pinned code hash and result."""
import hashlib
import json
from pathlib import Path
import sys

import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import repair_triplet_evaluator as repair


def layout(tmp_path):
    tree=tmp_path/"tree";output=tmp_path/"output"
    (tree/"scripts").mkdir(parents=True);output.mkdir()
    critical=tree/"scripts/run_search_recovery_triplets.py";critical.write_bytes(b'original training code')
    reader=tree/repair.READER;reader.write_bytes(b'def artifact_branch_plan():\n    pass\n')
    hashes={"scripts/run_search_recovery_triplets.py":hashlib.sha256(critical.read_bytes()).hexdigest()}
    receipt=output/"triplet_manifest.json";receipt.write_text(json.dumps({"code_sha256":hashes}))
    (output/"selected_checkpoint.pt").write_bytes(b'original checkpoint')
    (output/"predictions.npz").write_bytes(b'original predictions')
    return tree,output


def test_verification_preserves_all_existing_results_and_receipt(tmp_path):
    tree,output=layout(tmp_path)
    before={p:p.read_bytes() for p in list(output.iterdir())+list((tree/"scripts").iterdir())}
    report=repair.verify_training_code(tree,output)
    assert before=={p:p.read_bytes() for p in before}
    assert report["critical_training_code_hashes_unchanged"] and not report["triplet_receipt_modified"]


def test_modified_pinned_training_code_blocks_resume(tmp_path):
    tree,output=layout(tmp_path);(tree/"scripts/run_search_recovery_triplets.py").write_bytes(b'changed')
    with pytest.raises(ValueError,match="Pinned training code differs"):repair.verify_training_code(tree,output)


def test_pinned_reader_is_not_silently_removed_from_receipt(tmp_path):
    tree,output=layout(tmp_path);receipt=output/"triplet_manifest.json";value=json.loads(receipt.read_text())
    value["code_sha256"][repair.READER]="0"*64;receipt.write_text(json.dumps(value));before=receipt.read_bytes()
    with pytest.raises(ValueError,match="Pinned training code differs"):repair.verify_training_code(tree,output)
    assert receipt.read_bytes()==before


def test_repair_never_launches_local_model_training(tmp_path,monkeypatch):
    monkeypatch.setattr(repair.sys,"platform","darwin")
    monkeypatch.setattr(repair.subprocess,"Popen",lambda *a,**k:pytest.fail("local training attempted"))
    with pytest.raises(RuntimeError,match="CUDA server"):
        repair.main(["--tree",str(tmp_path/"tree"),"--output",str(tmp_path/"output")])
