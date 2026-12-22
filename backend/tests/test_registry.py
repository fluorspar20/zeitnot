import json
from pathlib import Path

import polars as pl
import pytest

from zeitnot.config import REPO_ROOT, PipelineConfig
from zeitnot.models import registry
from zeitnot.models.registry import check, code_state, main, read_entry, record, version_of

CLEAN = {"commit": "a" * 40, "uncommitted": []}


@pytest.fixture(scope="module")
def cfg() -> PipelineConfig:
    return PipelineConfig.from_yaml(REPO_ROOT / "config" / "pipeline.yaml")


@pytest.fixture
def out(tmp_path: Path) -> Path:
    """Folders with two "models" and one input."""
    out = tmp_path / "out"
    for name in ("m1", "m2"):
        (out / name).mkdir(parents=True)
        for f in registry.FILES[name]:
            (out / f).write_text(f"{f} content")
    (tmp_path / "data.parquet").write_bytes(b"rows")
    (tmp_path / "_manifest.json").write_text('{"months": ["2026-06"], "seed": 7}')
    return out


def add(out: Path, name: str, cfg: PipelineConfig, **kw) -> str:
    args = {"code": CLEAN, "positions": out.parent, "inputs": [out.parent / "data.parquet"],
            "cfg": cfg, "metrics": {"auc": 0.8}}  # fmt: skip
    return record(out, name, **(args | kw))


def validated(out: Path) -> None:
    (out / "validation").mkdir(exist_ok=True)
    versions = {n: version_of(out, n) for n in ("m1", "m2")}
    (out / "validation" / "_report.json").write_text(json.dumps({"versions": versions}))


def test_version_follows_the_content(out: Path) -> None:
    before = version_of(out, "m1")
    assert before == version_of(out, "m1") and before.startswith("m1-")
    (out / "m1" / "_report.json").write_text("{}")  # not part of the model
    assert version_of(out, "m1") == before
    (out / "m1" / "time.txt").write_text("changed")
    assert version_of(out, "m1") != before
    (out / "m1" / "time.txt").unlink()
    assert version_of(out, "m1") is None


def test_entry_says_how_the_model_was_made(out: Path, cfg: PipelineConfig) -> None:
    m1 = add(out, "m1", cfg)
    m2 = add(out, "m2", cfg, uses=("m1",))
    entry = read_entry(out, m2)
    assert entry["uses"] == {"m1": m1} and entry["metrics"] == {"auc": 0.8}
    run = entry["runs"][0]
    assert run["code"] == CLEAN and run["config"]["seed"] == cfg.seed
    assert run["data"]["sampling"] == {"months": ["2026-06"], "seed": 7}
    assert [x["bytes"] for x in run["inputs"].values()] == [4]
    add(out, "m2", cfg, uses=("m1",))  # the same result again: one version, two runs
    assert len(read_entry(out, m2)["runs"]) == 2


def test_incomplete_models_are_refused(out: Path, cfg: PipelineConfig) -> None:
    (out / "m2" / "weights.pt").unlink()
    with pytest.raises(FileNotFoundError):
        add(out, "m2", cfg)


def test_check_finds_what_no_longer_fits(out: Path, cfg: PipelineConfig) -> None:
    assert all("not registered" in p[0] for p in check(out).values())
    add(out, "m1", cfg)
    m2 = add(out, "m2", cfg, uses=("m1",))
    assert all(p == ["not covered by the last validation report"] for p in check(out).values())
    validated(out)
    assert not any(check(out).values()) and main(["check", "--out", str(out)]) == 0

    (out / "m1" / "time.txt").write_text("retrained")
    add(out, "m1", cfg, code={"commit": "b" * 40, "uncommitted": ["config/pipeline.yaml"]})
    problems = check(out)
    assert "built with m1-" in problems[m2][0]
    assert "uncommitted code: config/pipeline.yaml" in problems[version_of(out, "m1")][0]
    (out.parent / "data.parquet").write_bytes(b"other rows")
    assert any("has changed since" in p for p in check(out)[m2])
    (out.parent / "data.parquet").unlink()
    assert any("is gone" in p for p in check(out)[m2])
    assert main(["check", "--out", str(out)]) == 1


def test_folders_are_identified_by_names_and_sizes(tmp_path: Path) -> None:
    pl.DataFrame({"a": [1]}).write_parquet(tmp_path / "x.parquet")
    before = registry.fingerprint(tmp_path)
    assert before["files"] == 1 and before == registry.fingerprint(tmp_path)
    pl.DataFrame({"a": [1]}).write_parquet(tmp_path / "y.parquet")
    assert registry.fingerprint(tmp_path) != before
    with pytest.raises(FileNotFoundError):
        registry.fingerprint(tmp_path / "missing")


def test_code_state_names_the_commit() -> None:
    state = code_state()
    if state["commit"] is None:
        pytest.skip("not a git checkout")
    assert len(state["commit"]) == 40 and isinstance(state["uncommitted"], list)
