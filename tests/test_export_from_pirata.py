import json

import pandas as pd
import pytest

from ingest.export_from_pirata import (
    IntegrityError,
    lock_digest,
    read_dotenv,
    verify_lock,
    verify_split,
)
from ingest.pirata_data import SealedTestError, load_clips


def make_lock(test_ids):
    return {"test_youtube_ids": sorted(test_ids), "test_video_count": len(test_ids), "sha256": lock_digest(test_ids)}


@pytest.fixture
def good():
    clips = pd.DataFrame(
        {"clip_id": ["a", "b", "c", "d"], "youtube_id": ["v1", "v1", "v2", "v3"]}
    )
    split = pd.DataFrame(
        {
            "clip_id": ["a", "b", "c", "d"],
            "youtube_id": ["v1", "v1", "v2", "v3"],
            "group": ["g1", "g1", "g2", "g3"],
            "split": ["train", "train", "val", "test"],
        }
    )
    return clips, split, make_lock(["v3"])


def test_lock_digest_is_order_independent():
    assert lock_digest(["b", "a"]) == lock_digest(["a", "b"])


def test_verify_lock_rejects_tampered_list():
    lock = make_lock(["v1", "v2"])
    lock["test_youtube_ids"] = ["v1", "v9"]
    with pytest.raises(IntegrityError, match="sha256"):
        verify_lock(lock)


def test_verify_split_counts(good):
    counts = verify_split(*good)
    assert counts == {
        "train": {"clips": 2, "videos": 1},
        "val": {"clips": 1, "videos": 1},
        "test": {"clips": 1, "videos": 1},
    }


def test_verify_split_rejects_missing_clip(good):
    clips, split, lock = good
    with pytest.raises(IntegrityError, match="no split"):
        verify_split(clips, split[split["clip_id"] != "c"], lock)


def test_verify_split_rejects_video_leak(good):
    clips, split, lock = good
    split.loc[split["clip_id"] == "b", "split"] = "val"
    with pytest.raises(IntegrityError, match="youtube_id values span"):
        verify_split(clips, split, lock)


def test_verify_split_rejects_group_leak(good):
    clips, split, lock = good
    split.loc[split["clip_id"] == "c", "group"] = "g1"
    with pytest.raises(IntegrityError, match="group values span"):
        verify_split(clips, split, lock)


def test_verify_split_rejects_unlocked_test_video(good):
    clips, split, _ = good
    with pytest.raises(IntegrityError, match="TEST_LOCK"):
        verify_split(clips, split, make_lock(["v2"]))


def test_read_dotenv_strips_quotes(tmp_path):
    env = tmp_path / ".env"
    env.write_text('# c\nPOSTGRES_PASSWORD="s3cret"\nOTHER=x=y\n', encoding="utf-8")
    assert read_dotenv(env) == {"POSTGRES_PASSWORD": "s3cret", "OTHER": "x=y"}


def write_export(tmp_path, lock):
    rows = pd.DataFrame(
        {"clip_id": ["a", "b", "c"], "split": ["train", "val", "test"], "youtube_id": ["v1", "v2", "v3"]}
    )
    rows[rows["split"] != "test"].to_parquet(tmp_path / "clips_trainval.parquet", index=False)
    (tmp_path / "sealed").mkdir()
    rows[rows["split"] == "test"].to_parquet(tmp_path / "sealed" / "clips_test.parquet", index=False)
    (tmp_path / "test_lock.json").write_text(json.dumps(lock), encoding="utf-8")
    manifest = {"source": {"test_lock_sha256": lock["sha256"]}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_load_clips_defaults_to_trainval(tmp_path):
    write_export(tmp_path, make_lock(["v3"]))
    assert sorted(load_clips(data_dir=tmp_path)["clip_id"]) == ["a", "b"]
    assert list(load_clips("val", data_dir=tmp_path)["clip_id"]) == ["b"]


def test_load_clips_refuses_test_without_opt_in(tmp_path):
    write_export(tmp_path, make_lock(["v3"]))
    with pytest.raises(SealedTestError):
        load_clips(["val", "test"], data_dir=tmp_path)
    assert list(load_clips("test", data_dir=tmp_path, allow_sealed_test=True)["clip_id"]) == ["c"]


def test_load_clips_detects_changed_lock(tmp_path):
    write_export(tmp_path, make_lock(["v3"]))
    (tmp_path / "test_lock.json").write_text(json.dumps(make_lock(["v2"])), encoding="utf-8")
    with pytest.raises(SealedTestError, match="export time"):
        load_clips("test", data_dir=tmp_path, allow_sealed_test=True)
