"""Uploaded-data reconstruction and graceful deadline semantics, no real training."""
import hashlib
import io
from pathlib import Path
import sys
import zipfile

import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import prepare_uploaded_tinyimagenet as tiny
import run_stochastic_st_night_target4 as night
from test_night_target4 import fake_runtime,FakeTester


def write_parts(root):
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,"w") as z:
        for name,value in {"train/n1/images/one.JPEG":b'train',"val/images/one.JPEG":b'val',
                           "wnids.txt":b'n1\n',"val/val_annotations.txt":b'one.JPEG\tn1\n'}.items():
            z.writestr("tiny-imagenet-200/"+name,value)
    content=stream.getvalue();width=(len(content)+7)//8
    for i,name in enumerate(tiny.PART_NAMES):(root/name).write_bytes(content[i*width:(i+1)*width])
    return hashlib.sha256(content).hexdigest()


def test_eight_parts_order_atomic_extract_and_reuse(tmp_path):
    sha=write_parts(tmp_path)
    result=tiny.prepare(tmp_path,expected_sha256=sha,expected_images=(1,1))
    assert (result/"train/n1/images/one.JPEG").read_bytes()==b'train'
    assert all((tmp_path/p).is_file() for p in tiny.PART_NAMES)
    assert tiny.prepare(tmp_path,expected_sha256=sha,expected_images=(1,1))==result
    assert not list(tmp_path.glob(".tiny_*"))


def test_bad_or_missing_part_never_publishes_dataset(tmp_path):
    sha=write_parts(tmp_path)
    part=tmp_path/tiny.PART_NAMES[-1];part.write_bytes(b'wrong')
    with pytest.raises(ValueError,match="SHA256"):tiny.prepare(tmp_path,expected_sha256=sha,expected_images=(1,1))
    assert not (tmp_path/"imagenet/tiny-imagenet-200").exists()
    assert not (tmp_path/"tiny-imagenet-200.zip").exists()
    assert part.read_bytes()==b'wrong'
    part.unlink()
    with pytest.raises(FileNotFoundError,match="Missing uploaded parts"):tiny.prepare(tmp_path)


def test_deadline_before_search_starts_no_training(tmp_path):
    m=night.load_manifest(night.QUALITY8_CONFIG);events=[];FakeTester.events=events
    train,review,check=fake_runtime([20000000]*8,events)
    result=night.execute(m,tmp_path/"out",tmp_path/"reference",trainer=train,reviewer=review,
                        tester_class=FakeTester,check_recovery=check,deadline_unix=50,
                        search_reserve_seconds=60,recovery_reserve_seconds=90,clock=lambda:0)
    assert result["status"]=="time_budget_reached" and result["training_epochs_attributed"]==0
    assert result["deferred_stage"]["phase"]=="search" and events==[]


def test_deadline_retains_selected_search_and_resume_does_not_repeat_it(tmp_path):
    m=night.load_manifest(night.QUALITY8_CONFIG);events=[];FakeTester.events=events
    train,review,check=fake_runtime([20000000]*8,events);now=[0]
    def timed_train(*args,**kwargs):
        train(*args,**kwargs);now[0]+=60
    kwargs=dict(trainer=timed_train,reviewer=review,tester_class=FakeTester,check_recovery=check,
                search_reserve_seconds=60,recovery_reserve_seconds=90,clock=lambda:now[0])
    result=night.execute(m,tmp_path/"out",tmp_path/"reference",deadline_unix=100,**kwargs)
    first=m["candidates"][0]["id"]
    assert result["status"]=="time_budget_reached" and result["searches_completed"]==1
    assert result["training_epochs_attributed"]==60 and events==[("search",first)]
    assert result["deferred_stage"]["phase"]=="recovery"
    assert (tmp_path/"out"/first/"internal/search/selected_checkpoint.pt").is_file()
    events.clear()
    resumed=night.execute(m,tmp_path/"out",tmp_path/"reference",deadline_unix=10000,**kwargs)
    assert resumed["status"]=="target_completed"
    assert ("search",first) not in events
    assert events[:2]==[("recovery",first),("test",first)]
    assert sum(e[0]=="search" for e in events)==3


def test_cli_forwards_data_archive_and_deadline_without_training(tmp_path,monkeypatch):
    import torch
    m=night.load_manifest(night.QUALITY8_CONFIG);seen={}
    archive=tmp_path/"data/epoch_split_dense_reference_seed42_fresh_upload.tar.gz"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda,"is_available",lambda:True)
    monkeypatch.setattr(torch,"set_num_threads",lambda n:None)
    monkeypatch.setattr(night.fresh,"matching_reference",lambda *args:False)
    def prepare(study,args):
        seen["archive"]=args.reference_archive
        args.dense_source=tmp_path/"reference"
    monkeypatch.setattr(night.fresh,"prepare_reference",prepare)
    monkeypatch.setattr(night.queue,"validate_inputs",lambda cfg:{"sha256":m["reference_sha256"],
                        "initializer_model_state_hash":m["initializer_model_state_hash"]})
    def execute(manifest,output,dense,**kwargs):
        seen["deadline"]=kwargs["deadline_unix"]
        return {"status":"mock_only"}
    monkeypatch.setattr(night,"execute",execute)
    result=night.main(["--config",str(night.QUALITY8_CONFIG),"--shared-root",str(tmp_path),
                       "--reference-archive",str(archive),"--deadline-unix","36000"])
    assert result["status"]=="mock_only"
    assert seen=={"archive":archive.resolve(),"deadline":36000.0}



def test_actual_uploaded_filenames_with_dot_are_not_derived_from_script_constant(tmp_path):
    # Literal independent names reproduce the user's actual upload/screenshot.
    names=["tiny-imagenet-200.zip.part-a.sub-a","tiny-imagenet-200.zip.part-a.sub-b",
           "tiny-imagenet-200.zip.part-b.sub-a","tiny-imagenet-200.zip.part-b.sub-b",
           "tiny-imagenet-200.zip.part-c.sub-a","tiny-imagenet-200.zip.part-c.sub-b",
           "tiny-imagenet-200.zip.part-d.sub-a","tiny-imagenet-200.zip.part-d.sub-b"]
    for name in names:(tmp_path/name).write_bytes(b'uploaded')
    assert [p.name for p in tiny.find_parts(tmp_path)]==names


def test_legacy_hyphen_names_still_join_in_order(tmp_path):
    sha=write_parts(tmp_path)
    for old,new in zip(tiny.PART_NAMES,tiny.LEGACY_PART_NAMES):(tmp_path/old).rename(tmp_path/new)
    result=tiny.prepare(tmp_path,expected_sha256=sha,expected_images=(1,1))
    assert (result/"train/n1/images/one.JPEG").read_bytes()==b'train'


def test_missing_parts_diagnostic_shows_actual_existing_filenames(tmp_path):
    (tmp_path/"tiny-imagenet-200.zip.part-a.sub-a").write_bytes(b'partial')
    with pytest.raises(FileNotFoundError) as error:tiny.find_parts(tmp_path)
    assert "Found: tiny-imagenet-200.zip.part-a.sub-a" in str(error.value)
    assert str(tmp_path) in str(error.value)
