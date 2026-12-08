"""Export pirata's match-clip data into data/pirata/ as Parquet and JSON.

Reads from the pirata Postgres database (Docker container ``pirata-db-1``) inside
one read-only, repeatable-read transaction, joins in the v2 train/val/test split
and pirata's derived SFT fields, checks the split's integrity, and writes:

    data/pirata/
      clips_trainval.parquet      train + val clips (one row per clip)
      sealed/clips_test.parquet   test clips, kept apart; see ingest.pirata_data
      tags.parquet                tag vocabulary with synonyms
      position_transitions.parquet
      position_values.parquet
      knowledge_graph.json        copy of pirata/data/bjj_knowledge_graph.json
      test_lock.json              copy of pirata/data/match_split_v2/TEST_LOCK.json
      manifest.json               counts, checks and file hashes

Only match tables are read. Never export the users/sessions tables or copy the
pirata SQL dump: they contain password hashes.

Usage:
    docker start pirata-db-1
    uv run python -m ingest.export_from_pirata [--pirata-dir ../pirata] [--out data/pirata]

Connection: --dsn, else $PIRATA_DATABASE_URL, else postgres://pirata:<POSTGRES_PASSWORD
from <pirata-dir>/.env>@localhost:5432/pirata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import pandas as pd

SPLITS = ("train", "val", "test")

CLIPS_SQL = """
SELECT
    c.id::text                AS clip_id,
    c.youtube_id,
    c.start_seconds,
    c.end_seconds,
    c.note,
    c.source_id,
    c.source_group,
    f.footage_type,
    f.outcome,
    f.credit,
    f.division,
    f.gender,
    f.event,
    f.year,
    f.athlete1,
    f.athlete2,
    f.sport,
    es.note                   AS note_es,
    ARRAY(
        SELECT t.slug
        FROM match_clip_tags mt JOIN tags t ON t.id = mt.tag_id
        WHERE mt.clip_id = c.id
        ORDER BY t.slug
    )                         AS tags
FROM match_clips c
LEFT JOIN match_clip_facts f  ON f.clip_id = c.id
LEFT JOIN match_clip_notes es ON es.clip_id = c.id AND es.lang = 'es'
ORDER BY c.youtube_id, c.start_seconds, c.id
"""

TAGS_SQL = """
SELECT
    t.id::text AS tag_id,
    t.slug,
    t.category,
    COALESCE(array_agg(s.name ORDER BY s.name) FILTER (WHERE s.name IS NOT NULL), '{}') AS synonyms
FROM tags t
LEFT JOIN tag_synonyms s ON s.tag_id = t.id
GROUP BY t.id, t.slug, t.category
ORDER BY t.slug
"""

TRANSITIONS_SQL = """
SELECT from_slug, to_slug, p, observed, computed_at
FROM position_transitions
ORDER BY from_slug, to_slug
"""

VALUES_SQL = """
SELECT slug, visits, eventual, direct, horizon, computed_at
FROM position_values
ORDER BY slug
"""

# Fields pirata's export-video-sft.js derives from the note text. They are
# heuristics, not human labels, so they keep names that say so.
SFT_FIELDS = {
    "sft_index": "sft_index",  # row order in pirata's SFT file; its eval baselines depend on it
    "tags": "tags_sft",  # pirata's normalised tags; the gold tags its eval scores against
    "starting_position": "starting_position_heuristic",
    "note_clean": "note_clean",
    "note_role_normalized": "note_role_normalized",
}


class IntegrityError(RuntimeError):
    """The split or lock file does not match the database."""


# --------------------------------------------------------------------------- io


def read_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def resolve_dsn(cli_dsn: str | None, pirata_dir: Path) -> str:
    if cli_dsn:
        return cli_dsn
    if os.environ.get("PIRATA_DATABASE_URL"):
        return os.environ["PIRATA_DATABASE_URL"]
    password = read_dotenv(pirata_dir / ".env").get("POSTGRES_PASSWORD")
    if not password:
        raise SystemExit(
            "No database connection: pass --dsn, set PIRATA_DATABASE_URL, "
            f"or put POSTGRES_PASSWORD in {pirata_dir / '.env'}"
        )
    return f"postgresql://pirata:{quote(password, safe='')}@localhost:5432/pirata"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_tables(dsn: str) -> dict[str, pd.DataFrame]:
    import psycopg

    with psycopg.connect(dsn, connect_timeout=10) as conn:
        conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
        conn.read_only = True  # the server rejects any write in this session
        with conn.transaction(), conn.cursor() as cur:
            out = {}
            for name, sql in (
                ("clips", CLIPS_SQL),
                ("tags", TAGS_SQL),
                ("position_transitions", TRANSITIONS_SQL),
                ("position_values", VALUES_SQL),
            ):
                cur.execute(sql)
                cols = [d.name for d in cur.description]
                out[name] = pd.DataFrame(cur.fetchall(), columns=cols)
            return out


# --------------------------------------------------------------------- checks


def lock_digest(test_youtube_ids: list[str]) -> str:
    """Same digest pirata's make-clean-split.py writes into TEST_LOCK.json."""
    return hashlib.sha256("\n".join(sorted(test_youtube_ids)).encode()).hexdigest()


def verify_lock(lock: dict) -> None:
    ids = lock["test_youtube_ids"]
    if len(ids) != lock["test_video_count"]:
        raise IntegrityError(
            f"TEST_LOCK lists {len(ids)} videos but says test_video_count={lock['test_video_count']}"
        )
    if lock_digest(ids) != lock["sha256"]:
        raise IntegrityError("TEST_LOCK sha256 does not match its test_youtube_ids list")


def verify_split(clips: pd.DataFrame, split: pd.DataFrame, lock: dict) -> dict:
    """Check that the split covers the database exactly and has no leakage.

    ``clips`` needs clip_id, youtube_id. ``split`` needs clip_id, youtube_id,
    group, split. Returns a dict of counts for the manifest.
    """
    problems: list[str] = []

    dupes = split["clip_id"][split["clip_id"].duplicated()]
    if len(dupes):
        problems.append(f"{len(dupes)} clip ids appear in more than one split row")

    db_ids, split_ids = set(clips["clip_id"]), set(split["clip_id"])
    if missing := db_ids - split_ids:
        problems.append(f"{len(missing)} database clips have no split (e.g. {sorted(missing)[:3]})")
    if extra := split_ids - db_ids:
        problems.append(f"{len(extra)} split clips are not in the database (e.g. {sorted(extra)[:3]})")

    merged = split.merge(clips[["clip_id", "youtube_id"]], on="clip_id", suffixes=("", "_db"))
    bad_vid = merged[merged["youtube_id"] != merged["youtube_id_db"]]
    if len(bad_vid):
        problems.append(f"{len(bad_vid)} clips have a different youtube_id in the split than in the database")

    unknown = set(split["split"]) - set(SPLITS)
    if unknown:
        problems.append(f"unknown split names: {sorted(unknown)}")

    for key in ("youtube_id", "group"):
        per = split.groupby(key)["split"].nunique()
        if (leaky := per[per > 1]).size:
            problems.append(f"{leaky.size} {key} values span more than one split (e.g. {list(leaky.index[:3])})")

    test_videos = set(split.loc[split["split"] == "test", "youtube_id"])
    locked = set(lock["test_youtube_ids"])
    if test_videos != locked:
        problems.append(
            f"test split videos differ from TEST_LOCK: {len(test_videos - locked)} unlocked, "
            f"{len(locked - test_videos)} locked but absent"
        )

    if problems:
        raise IntegrityError("Split integrity check failed:\n  - " + "\n  - ".join(problems))

    counts = {}
    for name in SPLITS:
        part = split[split["split"] == name]
        counts[name] = {"clips": int(len(part)), "videos": int(part["youtube_id"].nunique())}
    return counts


# ----------------------------------------------------------------------- main


def build_clip_table(
    clips: pd.DataFrame, split: pd.DataFrame, sft: pd.DataFrame
) -> pd.DataFrame:
    df = clips.merge(split[["clip_id", "split", "group"]], on="clip_id", how="left", validate="1:1")
    sft = sft[["clip_id", *SFT_FIELDS]].rename(columns=SFT_FIELDS)
    df = df.merge(sft, on="clip_id", how="left", validate="1:1")
    df["duration_seconds"] = df["end_seconds"] - df["start_seconds"]
    df["year"] = df["year"].astype("Int64")
    df["tags"] = df["tags"].map(list)
    df["tags_sft"] = df["tags_sft"].map(list, na_action="ignore")
    df["sft_index"] = df["sft_index"].astype("Int64")
    lead = ["clip_id", "split", "group", "youtube_id", "start_seconds", "end_seconds", "duration_seconds"]
    return df[lead + [c for c in df.columns if c not in lead]]


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def export(pirata_dir: Path, out_dir: Path, dsn: str) -> dict:
    split_dir = pirata_dir / "data" / "match_split_v2"
    sft_dir = pirata_dir / "data" / "match_sft_v2"
    kg_path = pirata_dir / "data" / "bjj_knowledge_graph.json"
    lock_path = split_dir / "TEST_LOCK.json"

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    verify_lock(lock)

    split = pd.DataFrame(
        [{"clip_id": r.pop("id"), **r} for s in SPLITS for r in read_jsonl(split_dir / f"{s}_clips.jsonl")]
    )
    sft = pd.DataFrame(
        [{**r, "sft_index": i} for s in SPLITS for i, r in enumerate(read_jsonl(sft_dir / f"video_sft_{s}.jsonl"))]
    )

    tables = fetch_tables(dsn)
    counts = verify_split(tables["clips"], split, lock)
    clip_table = build_clip_table(tables["clips"], split, sft)

    # Stage everything, then swap it into place so a failed run leaves the old export intact.
    stage = out_dir.with_name(out_dir.name + ".tmp")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    write_parquet(clip_table[clip_table["split"] != "test"], stage / "clips_trainval.parquet")
    write_parquet(clip_table[clip_table["split"] == "test"], stage / "sealed" / "clips_test.parquet")
    for name in ("tags", "position_transitions", "position_values"):
        write_parquet(tables[name], stage / f"{name}.parquet")
    shutil.copyfile(kg_path, stage / "knowledge_graph.json")
    shutil.copyfile(lock_path, stage / "test_lock.json")

    files = {
        p.relative_to(stage).as_posix(): sha256_file(p)
        for p in sorted(stage.rglob("*"))
        if p.is_file()
    }
    manifest = {
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "database": "pirata (match tables only)",
            "split": "pirata data/match_split_v2",
            "split_salt": lock["salt"],
            "test_lock_sha256": lock["sha256"],
            "derived_fields": "tags_sft, starting_position_heuristic, note_clean and note_role_normalized "
            "come from pirata's export-video-sft.js text heuristics, not human labels; "
            "sft_index is the clip's row order in that export",
        },
        "checks": [
            "TEST_LOCK sha256 matches its video list",
            "every database clip is in exactly one split, and vice versa",
            "no youtube_id or split group spans two splits",
            "test split videos equal the TEST_LOCK list",
        ],
        "counts": {
            "clips": int(len(clip_table)),
            "videos": int(clip_table["youtube_id"].nunique()),
            "splits": counts,
            "clips_without_tags": int((clip_table["tags"].map(len) == 0).sum()),
            "clips_without_sft_fields": int(clip_table["note_clean"].isna().sum()),
            "tags": int(len(tables["tags"])),
            "position_transitions": int(len(tables["position_transitions"])),
            "position_values": int(len(tables["position_values"])),
        },
        "files": files,
    }
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    stage.rename(out_dir)
    return manifest


def main(argv: list[str] | None = None) -> int:
    repo = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pirata-dir", type=Path, default=repo.parent / "pirata")
    ap.add_argument("--out", type=Path, default=repo / "data" / "pirata")
    ap.add_argument("--dsn", help="Postgres URL (default: $PIRATA_DATABASE_URL or built from pirata/.env)")
    args = ap.parse_args(argv)

    try:
        manifest = export(args.pirata_dir.resolve(), args.out.resolve(), resolve_dsn(args.dsn, args.pirata_dir))
    except IntegrityError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    c = manifest["counts"]
    print(f"Exported {c['clips']} clips from {c['videos']} videos to {args.out}")
    for name, s in c["splits"].items():
        print(f"  {name:5s} {s['clips']:6d} clips  {s['videos']:5d} videos" + ("  (sealed/)" if name == "test" else ""))
    print(f"  tags {c['tags']}, transitions {c['position_transitions']}, position values {c['position_values']}")
    if c["clips_without_tags"] or c["clips_without_sft_fields"]:
        print(f"  note: {c['clips_without_tags']} clips without tags, "
              f"{c['clips_without_sft_fields']} without pirata SFT fields")
    return 0


if __name__ == "__main__":
    sys.exit(main())
