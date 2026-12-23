"""Fetch only the six input files missing from QtSLiM/recipes."""
import argparse
import hashlib
from pathlib import Path
import tempfile
import urllib.request
import zipfile


# URLs come from the model comments in recipes 5.3.5, 8.2.2, 17.10 and 19.12.
# Pin only the input members. The archive also contains changing scripts.
ARCHIVES = {
    "SLiM_Recipes": {
        "migration.csv": "b1ec7acdc707e04b28ef3a6adc8856ffa9c0866a8b8fea6aa29ed63ebfe094a4",
        "Comeron_100kb_chr2L.txt": "ecb5c06002e9fd8dad9923c3b3566a8fca9a3a5dc95c469f93dfe29d4484708d",
        "FASTA.txt": "9318aa93595c37772b9520156435d49e11568abdfaf96eb094e4b9caa1641033",
        "world_map_540x217.png": "f79c20b8f672201bddf51d897b3ecd34c218762353994dc5133c46f0ed0e570f",
    },
    "recipe_19_12_files": {
        "chr22_filtered.recode.vcf": "59e9a6b3ab626c50cfb7cb4dc455c5a561885ad5accf3c494e40b4dc0fb51210",
        "hs37d5_chr22_patched.fa": "40c9caf1dbe5728674e83e88e9c83d2409e3d2b8a14218f56105d9dfdfb487bf",
    },
}


def fetch(out, archives=None):
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for stem, files in ARCHIVES.items():
            name = stem + ".zip"
            archive = (archives or Path(tmp)) / name
            if not archives:
                urllib.request.urlretrieve("https://benhaller.com/slim/" + name, archive)
            with zipfile.ZipFile(archive) as bundle:
                for member, expected in files.items():
                    target = out / member
                    data = bundle.read(f"{stem}/{member}")
                    if hashlib.sha256(data).hexdigest() != expected:
                        raise ValueError(f"Unexpected input content for {member}")
                    if target.exists():
                        if target.read_bytes() != data:
                            raise FileExistsError(f"Different data already at {target}")
                    else:
                        with target.open("xb") as dest:
                            dest.write(data)
                    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="data directory for --recipe-data")
    parser.add_argument("--archives", type=Path, help="read previously downloaded ZIPs from this folder")
    args = parser.parse_args()
    fetch(args.out, args.archives)
