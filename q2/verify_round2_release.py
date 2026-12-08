"""Verify the published bytes and experiment archives, optionally after a clean index export."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
OUT = Path("outputs/q2")


def load_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def expected_files():
    release = load_json(OUT / "round2_release_checks.json")
    protocol = load_json(OUT / "q2_instrument_protocol.json")
    files = {}
    for folder, mapping in (
        (Path(), release["locked_bytes"]),
        (OUT, release["file_sha256"]),
        (OUT, protocol["captured_sha256"]),
        (Path("shared"), protocol["shared_sha256"]),
        (Path("q2"), protocol["model_code_sha256"]),
        (Path("shared"), {"splits_3x5.json": protocol["splits_sha256"]}),
    ):
        for name, digest in mapping.items():
            path = folder / name
            if files.setdefault(path, digest) != digest:
                raise ValueError(f"Conflicting published hashes for {path}")
    return files


def verify_files(base, files):
    for path, expected in files.items():
        if sha256((base / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Released bytes differ at {path}")


def verify_archives():
    folder = ROOT / OUT / "round2_evidence"
    trials = sorted(folder.glob("R2-*.zip"))
    if [p.name[3:5] for p in trials] != [f"{n:02d}" for n in range(1,68)]:
        raise ValueError("Incomplete candidate archive sequence")
    for path in folder.glob("*.zip"):
        with ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"Corrupt ZIP {path.name}")
            if path in trials:
                for name, expected in json.loads(archive.read("sha256.json")).items():
                    if sha256(archive.read(name)).hexdigest() != expected:
                        raise ValueError(f"{path.name} differs at {name}")
    with ZipFile(folder / "round2_replay_sources.zip") as archive:
        snapshots = json.loads(archive.read("snapshots.json"))
        objects = {d for files in snapshots.values() for d in files.values()}
        for digest in objects:
            if sha256(archive.read("source/" + digest)).hexdigest() != digest:
                raise ValueError(f"Corrupt source object {digest}")
    return len(trials), len(snapshots), len(objects)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--staged-checkout", action="store_true",
                    help="Also check an index export under both Git autocrlf settings")
    args = ap.parse_args()
    files = expected_files()
    verify_files(ROOT, files)
    trials, snapshots, objects = verify_archives()
    print(f"Verified {len(files)} release files, {trials} trials, {snapshots} source snapshots and {objects} source objects.")
    if args.staged_checkout:
        for setting in ("true", "false"):
            with TemporaryDirectory(prefix="q2-release-") as folder:
                dest = Path(folder)
                subprocess.run(["git", "-c", "core.autocrlf=" + setting, "checkout-index",
                                "--prefix=" + dest.as_posix() + "/", "--",
                                *sorted(p.as_posix() for p in files)], cwd=ROOT, check=True)
                verify_files(dest, files)
            print(f"Clean index export matched SHA-256 with core.autocrlf={setting}.")


if __name__ == "__main__":
    main()
