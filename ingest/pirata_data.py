"""Load the pirata export written by ``ingest.export_from_pirata``.

The test split is sealed: tune and select on val only, and score test once at
the end. ``load_clips`` refuses the test split unless ``allow_sealed_test=True``
is passed, and checks the test lock every time it is opened.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data" / "pirata"


class SealedTestError(PermissionError):
    """Raised when the sealed test split is requested without explicit opt-in."""


def load_manifest(data_dir: Path = DEFAULT_DIR) -> dict:
    return json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))


def load_clips(
    splits: Iterable[str] = ("train", "val"),
    *,
    data_dir: Path = DEFAULT_DIR,
    allow_sealed_test: bool = False,
) -> pd.DataFrame:
    splits = (splits,) if isinstance(splits, str) else tuple(splits)
    unknown = set(splits) - {"train", "val", "test"}
    if unknown:
        raise ValueError(f"unknown split(s): {sorted(unknown)}")

    frames = []
    trainval = [s for s in splits if s != "test"]
    if trainval:
        df = pd.read_parquet(data_dir / "clips_trainval.parquet")
        frames.append(df[df["split"].isin(trainval)])

    if "test" in splits:
        if not allow_sealed_test:
            raise SealedTestError(
                "The test split is sealed. Tune on val; load test only for the single final "
                "evaluation, with allow_sealed_test=True, and log the run."
            )
        _check_test_lock(data_dir)
        frames.append(pd.read_parquet(data_dir / "sealed" / "clips_test.parquet"))

    return pd.concat(frames, ignore_index=True)


def _check_test_lock(data_dir: Path) -> None:
    from ingest.export_from_pirata import lock_digest

    lock = json.loads((data_dir / "test_lock.json").read_text(encoding="utf-8"))
    if lock_digest(lock["test_youtube_ids"]) != lock["sha256"]:
        raise SealedTestError("test_lock.json does not match its sha256; the test split may have changed")
    if load_manifest(data_dir)["source"]["test_lock_sha256"] != lock["sha256"]:
        raise SealedTestError("test_lock.json differs from the lock recorded at export time")


def load_tags(data_dir: Path = DEFAULT_DIR) -> pd.DataFrame:
    return pd.read_parquet(data_dir / "tags.parquet")


def load_position_transitions(data_dir: Path = DEFAULT_DIR) -> pd.DataFrame:
    return pd.read_parquet(data_dir / "position_transitions.parquet")


def load_position_values(data_dir: Path = DEFAULT_DIR) -> pd.DataFrame:
    return pd.read_parquet(data_dir / "position_values.parquet")


def load_knowledge_graph(data_dir: Path = DEFAULT_DIR) -> dict:
    return json.loads((data_dir / "knowledge_graph.json").read_text(encoding="utf-8"))
