"""Verify release sources and compile the same libraries as the HD batch job."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

BASE = Path(__file__).resolve().parent
RUNTIME = BASE / "runtime"
LIBS = ("wire.so", "miphys_osem.so", "tof311.so")
RECEIPT = RUNTIME / "build-receipt.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    manifest = RUNTIME / "SHA256SUMS"
    rows = manifest.read_text().splitlines()
    names = set()
    for row in rows:
        expected, name = row.split("  ")
        if name != Path(name).name or name in names or sha(RUNTIME / name) != expected:
            raise ValueError(f"Changed or invalid runtime file: {name}")
        names.add(name)
    original = json.loads((BASE / "upstream.json").read_bytes())["files"]
    if len(original) != 161 or names != {Path(p).name for p in original} | {"engine_v02.py", "projector-files.json"}:
        raise ValueError("Unexpected runtime inventory")
    for path, expected in original.items():
        if path != "ab6_batch/web_batch.py" and sha(RUNTIME / Path(path).name) != expected:
            raise ValueError(f"Upstream source changed: {path}")
    return sha(manifest)


def check_build():
    if not RECEIPT.is_file():
        raise ValueError("Build the release first with python3 build.py")
    record = json.loads(RECEIPT.read_bytes())
    if (record["runtime"] != sha(RUNTIME / "SHA256SUMS") or
            record["libraries"] != {name: sha(RUNTIME / name) for name in LIBS}):
        raise ValueError("Build receipt mismatch. Run python3 build.py before starting new work.")
    return record["runtime"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check source inventory only")
    args = parser.parse_args()
    version = verify()
    print(f"Verified 163 files. Runtime SHA-256 {version}", flush=True)
    if args.verify:
        return
    env = os.environ.copy()
    env.setdefault("MPI_CC", "mpicc")
    with tempfile.TemporaryDirectory(dir=RUNTIME) as tmp:
        target = Path(tmp)
        subprocess.run(["bash", "build.sh", str(target)], cwd=RUNTIME, env=env, check=True)
        record = dict(runtime=version, libraries={name: sha(target / name) for name in LIBS},
                      compiler=env.get("CXX", "g++"), mpi=env["MPI_CC"])
        (target / RECEIPT.name).write_text(json.dumps(record, indent=2) + "\n")
        for name in (*LIBS, RECEIPT.name):
            (target / name).replace(RUNTIME / name)
    check_build()
    print("Built MIPHYS Engine v0.2 for the current CPU and MPI installation.")


if __name__ == "__main__":
    main()
