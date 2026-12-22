"""Model registry: which data, settings and code produced each model, and how well it did.

A version is the model's name plus a hash of its files, so it cannot be mislabelled: the
same files always have the same version, and any change gives a new one. Each version has
one JSON file in ``OUT/registry/`` with its scores, the versions of the models it was
built with, and one entry per run that produced it: time, git commit (and whether the
code differed from it), input files with hashes, data manifests, full configuration and
package versions. Training the same model again adds a run, which shows that it can be
reproduced.

Plain JSON files instead of a tracking server: a handful of models, trained by one person
on one machine, and the entries stay readable without any tool.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

from zeitnot.config import REPO_ROOT, PipelineConfig, get_settings
from zeitnot.data.parts import write_atomic_json

# The files that make up each model, relative to the output folder. Reports are left out:
# they do not change what the model does.
FILES = {
    "m0": ["budgets_m0.parquet"],
    "m1": ["m1/model.json", "m1/success.txt", "m1/time.txt"],
    "m2": ["m2/model.json", "m2/weights.pt"],
    "m2b": ["m2b/model.json", "m2b/weights.pt"],
    "m3": ["m3/model.json", "m3/posterior.npz"],
    "position_budgets": ["position_budgets.parquet", "reference_clocks.parquet"],
}
PACKAGES = ["lightgbm", "numpy", "polars", "pyro-ppl", "torch"]
CODE = ["backend/src", "backend/uv.lock", "config", "scripts"]


def file_hash(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(path: Path) -> dict[str, Any]:
    """A file by content; a folder (raw game data, large) by its file names and sizes."""
    if path.is_file():
        return {"bytes": path.stat().st_size, "sha256": file_hash(path)}
    files = sorted(p for p in path.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no data at {path}")
    listing = [[p.relative_to(path).as_posix(), p.stat().st_size] for p in files]
    names = hashlib.sha256(json.dumps(listing).encode()).hexdigest()
    return {"files": len(files), "bytes": sum(s for _, s in listing), "names_and_sizes": names}


def version_of(out_dir: Path, name: str) -> str | None:
    """Version of the files now in ``out_dir``, or None if the model is not there."""
    paths = [out_dir / f for f in FILES[name]]
    if not all(p.exists() for p in paths):
        return None
    text = "".join(f"{f}:{file_hash(p)}\n" for f, p in zip(FILES[name], paths, strict=True))
    return f"{name}-{hashlib.sha256(text.encode()).hexdigest()[:10]}"


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.rstrip("\n")


def code_state() -> dict[str, Any]:
    """The commit, and the code files that differed from it."""
    changed = _git("status", "--porcelain", "--untracked-files=all", "--", *CODE)
    return {
        "commit": _git("rev-parse", "HEAD"),
        "uncommitted": None if changed is None else [x[3:] for x in changed.splitlines()],
    }


def _packages() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = package_version(name)
        except PackageNotFoundError:
            continue
    return out


def _data_manifests(positions: Path) -> dict[str, Any]:
    """How the positions were sampled (months, seed) and labeled (engine settings)."""
    found = {
        "sampling": positions / "_manifest.json",
        "labels": positions / "labels/_manifest.json",
    }
    return {k: json.loads(p.read_text(encoding="utf-8")) for k, p in found.items() if p.exists()}


def entry_path(out_dir: Path, version: str) -> Path:
    return out_dir / "registry" / f"{version}.json"


def read_entry(out_dir: Path, version: str) -> dict[str, Any] | None:
    path = entry_path(out_dir, version)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def record(
    out_dir: Path, name: str, *, code: dict[str, Any], positions: Path, inputs: list[Path],
    cfg: PipelineConfig, metrics: dict[str, Any], uses: tuple[str, ...] = (),
) -> str:  # fmt: skip
    """Register the files just written. ``code``: code_state() from the start of the run,
    because the files may be edited while it is going on."""
    version = version_of(out_dir, name)
    if version is None:
        raise FileNotFoundError(f"{name} is not complete in {out_dir}")
    run = {
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": code,
        "inputs": {p.resolve().as_posix(): fingerprint(p) for p in inputs},
        "data": _data_manifests(positions),
        "config": cfg.model_dump(mode="json"),
        "packages": _packages(),
    }
    old = read_entry(out_dir, version)
    entry = {
        "version": version,
        "name": name,
        "uses": {m: version_of(out_dir, m) for m in uses},
        "metrics": metrics,
        "runs": [*(old["runs"] if old else []), run],
    }
    path = entry_path(out_dir, version)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic_json(path, entry)
    return version


def check(out_dir: Path) -> dict[str, list[str]]:
    """Problems per model now in ``out_dir``; an empty list means it is fully traceable."""
    current = {n: v for n in FILES if (v := version_of(out_dir, n))}
    validation = out_dir / "validation" / "_report.json"
    validated = {}
    if validation.exists():
        validated = json.loads(validation.read_text(encoding="utf-8")).get("versions", {})
    out: dict[str, list[str]] = {}
    hashes: dict[str, dict[str, Any] | None] = {}
    for name, version in current.items():
        problems = out.setdefault(version, [])
        entry = read_entry(out_dir, version)
        if entry is None:
            problems.append("not registered: train it again")
            continue
        for model, used in entry["uses"].items():
            if current.get(model) != used:
                problems.append(f"built with {used}, but {model} is now {current.get(model)}")
        run = entry["runs"][-1]
        for path, then in run["inputs"].items():
            if path not in hashes:
                p = Path(path)
                hashes[path] = fingerprint(p) if p.exists() else None
            if hashes[path] != then:
                gone = "is gone" if hashes[path] is None else "has changed since"
                problems.append(f"input {path} {gone}")
        if run["code"]["commit"] is None:
            problems.append("the code version is unknown")
        elif run["code"]["uncommitted"]:
            problems.append(f"built with uncommitted code: {', '.join(run['code']['uncommitted'])}")
        if name in ("m1", "m2", "m2b", "m3") and validated.get(name) != version:
            problems.append("not covered by the last validation report")
    return out


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=["list", "show", "check"])
    p.add_argument("version", nargs="?", help="for show")
    p.add_argument("--out", type=Path, default=settings.processed_dir)
    args = p.parse_args(argv)
    if args.command == "show":
        entry = read_entry(args.out, args.version) if args.version else None
        if entry is None:
            p.error("show needs a registered version (see list)")
        print(json.dumps(entry, indent=1))
        return 0
    if args.command == "list":
        current = {version_of(args.out, n) for n in FILES}
        entries = [
            json.loads(f.read_text(encoding="utf-8"))
            for f in (args.out / "registry").glob("*.json")
        ]
        for e in sorted(entries, key=lambda e: e["runs"][-1]["finished"]):
            run = e["runs"][-1]
            commit = (run["code"]["commit"] or "unknown")[:7]
            dirty = "+changes" if run["code"]["uncommitted"] else ""
            mark = "*" if e["version"] in current else " "
            print(f"{mark} {e['version']:<28} {run['finished']}  {commit}{dirty}  "
                  f"runs: {len(e['runs'])}")  # fmt: skip
        print("* = the files now in use")
        return 0
    result = check(args.out)
    for version, problems in result.items():
        print(f"{'ok  ' if not problems else 'FAIL'} {version}")
        for problem in problems:
            print(f"       {problem}")
    return 1 if any(result.values()) or not result else 0
