"""Join the user's eight TinyImageNet zip parts and restore the known dataset."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
import zipfile

EXPECTED_SHA256="6198c8ae015e2b3e007c7841da39ec069199b9aa3bfa943a462022fe5e43c821"
PART_NAMES=[f"tiny-imagenet-200.zip.part-{a}.sub-{b}" for a in "abcd" for b in "ab"]
LEGACY_PART_NAMES=[f"tiny-imagenet-200.zip.part-{a}-sub-{b}" for a in "abcd" for b in "ab"]


def digest(path):
    result=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):result.update(chunk)
    return result.hexdigest()


def find_parts(data_dir):
    """Use a complete known naming layout in the original byte order."""
    data_dir=Path(data_dir)
    for names in (PART_NAMES,LEGACY_PART_NAMES):
        parts=[data_dir/name for name in names]
        if all(p.is_file() for p in parts):return parts
    found=sorted(p.name for p in data_dir.glob("tiny-imagenet-200*") if p.is_file())
    raise FileNotFoundError(f"Missing uploaded parts in {data_dir}. Expected all8files named "
                            "tiny-imagenet-200.zip.part-a.sub-a through part-d.sub-b "
                            "(legacy part-a-sub-a also supported). Found: "+", ".join(found))


def verify_tree(root,expected_images):
    train=sum(1 for _ in (root/"train").glob("*/images/*.JPEG"))
    valid=sum(1 for _ in (root/"val/images").glob("*.JPEG"))
    if ((train,valid)!=expected_images or not (root/"wnids.txt").is_file()
            or not (root/"val/val_annotations.txt").is_file()):
        raise ValueError(f"Incomplete TinyImageNet retained: {root}; train={train}, validation={valid}")


def prepare(data_dir,*,expected_sha256=EXPECTED_SHA256,expected_images=(100000,10000)):
    data_dir=Path(data_dir).resolve()
    destination=data_dir/"imagenet/tiny-imagenet-200"
    if destination.exists():
        verify_tree(destination,expected_images)
        print(f"Reusing complete TinyImageNet: {destination}",flush=True)
        return destination
    archive=data_dir/"tiny-imagenet-200.zip"
    if not archive.exists():
        parts=find_parts(data_dir)
        with tempfile.TemporaryDirectory(prefix=".tiny_join_",dir=data_dir) as temporary:
            joined=Path(temporary)/archive.name
            with joined.open("wb") as output:
                for part in parts:
                    print(f"Joining {part.name}",flush=True)
                    with part.open("rb") as source:shutil.copyfileobj(source,output)
            if digest(joined)!=expected_sha256:raise ValueError("Joined TinyImageNet SHA256 differs; uploaded parts retained")
            joined.rename(archive)
    if digest(archive)!=expected_sha256:raise ValueError("Existing TinyImageNet zip SHA256 differs; not overwritten")
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tiny_extract_",dir=destination.parent) as temporary:
        with zipfile.ZipFile(archive) as source:source.extractall(temporary)
        tree=Path(temporary)/"tiny-imagenet-200"
        verify_tree(tree,expected_images)
        tree.rename(destination)
    print(f"Restored TinyImageNet: {destination}; original eight parts retained",flush=True)
    return destination


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=Path.cwd()/"data")
    prepare(parser.parse_args().data_dir)
