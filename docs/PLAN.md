# Commentator: Build Plan

Goal: take a video of a grappling match and produce accurate, readable commentary: a continuous timeline of positions and events, a score, and play-by-play text.

```
video ──► [1 Perception] ──► [2 Position state] ──► [3 Events + scoring] ──► [4 Narration] ──► commentary
            shots, detect,      per-frame position      sweeps, passes,          LLM writes text
            track, pose         and who holds it        takedowns, subs          from the timeline
```

## Starting point: what pirata already gives us

The sibling repo `../pirata` already holds a lot of the groundwork. This plan reuses it rather than starting over.

| Asset | Where in pirata | Use here |
|---|---|---|
| **14,410 human-written exchange notes** (about 223 chars each). Each is tied to `youtube_id` + `start_seconds`/`end_seconds`. They come from 1,800 YouTube videos and cover 51 h of clip windows. | `match_clips` table; `data/match_sft_v2/*.jsonl` | Weak labels (start position, tags, outcome). Style corpus for narration. Training data for a VLM. |
| **Tag vocabulary**: about 160 slugs (position, submission, pass, escape) with synonyms, plus a knowledge graph | `tags`, `tag_synonyms`, `data/bjj_knowledge_graph.json` | The label schema. Don't invent a new one. |
| **Position transition prior**, a Markov chain of which positions follow which | `position_transitions`, `position_values`; `scripts/markov.py` | Transition matrix for the HMM decoder (Phase 3) |
| **Per-clip facts**: outcome, credit, athlete names, event, year, footage type. `starting_position` (24 values) is **not stored**: pirata's SFT export guesses it from the note text, and it is often wrong (e.g. "standing" for a note that starts in 3-4 mount). Exported as `starting_position_heuristic`. Athlete names are missing for about 55% of clips and event for about 31%. | `match_clip_facts`; `scripts/export-video-sft.js` | Clip-level supervision and eval; hand-check before trusting `starting_position` |
| **Clean split**, disjoint by video, event+year and athlete pair: train 12,342 / val 854 / **test 1,214 (sealed)** | `scripts/make-clean-split.py`, `data/match_split_v2/TEST_LOCK.json` | **Reuse as-is.** Results stay comparable and the sealed test stays honest. |
| **Fine-tuned VLM baseline**: Qwen2.5-VL-7B QLoRA, 8 frames per clip | `out/match_v2_run1/`, `MATCH_CAPTIONING_PLAN_V2.md` | Baseline numbers already exist (below) |
| **Code**: anti-block yt-dlp fetcher, motion-based exchange windows, frame slicer, honest eval with bootstrap confidence intervals, RunPod launcher | `scripts/fetch-clip-frames.py`, `caption-unseen-match.py`, `eval-match-caption.py`, `launch-match-pod.py` | Port into `commentator/` |
| Frames only: 8 per clip at 392×224 (train+val), and 16 per clip at 360p in `../bjj-coach` | `tmp/match_frames_*.tar` | Enough for clip-level VLM work. **Too sparse for pose tracking.** |

### What pirata does *not* have (the gaps this project must fill)

- **No match video on disk.** It has to be re-downloaded by `youtube_id`, and about 61 of 1,800 videos are already gone.
- **No dense labels.** The notes are sparse highlights (about 8 per video), with no position timeline for the moments between them.
- **No scores or points** anywhere.
- **No spoken commentary or match transcripts.** The notes are written descriptions of single exchanges, not running play-by-play.

### What the data mix implies

- **About 60% no-gi competition, 16% wrestling, 13% training footage, only about 5% gi.** The main ruleset is therefore **no-gi (ADCC-style and submission-only)**, not IBJJF gi. The scoring engine has to support several rulesets.
- **Most of it is broadcast footage** (FloGrappling 6k clips, PGF, UWW). Detecting shot changes and replays is needed from day one, not as a late extra.
- The ViCoS dataset is **gi sparring from fixed phone cameras**, so it doesn't match this footage well. It's still useful to pre-train the position classifier, but it is not the main data source.

### Lessons carried over from pirata (do not repeat these)

1. **Tune on val, score test once.** Pirata's Phases 8–21 reported tag F1 of 100% and ROUGE-L of 0.77, but they were tuned on the test clips and are invalid. Same rules here: one prediction per clip, no best-of-N against references, and scores reported with video-level bootstrap confidence intervals.
2. **Always compare against a constant prediction.** A single constant note scored 0.246 ROUGE-L, so word-overlap scores like ROUGE are not a good measure of commentary. Judge commentary by faithfulness and human rating instead.
3. **Drawing masks or skeletons onto frames hurt the VLM** (pirata Phase 5). Give it clean RGB frames, and pass pose information as text or structured features.
4. **Data transfer was the bottleneck.** Pod runs 3–5 aborted because uploading the frame tarball took over 900 s. Keep data on the GPU host, or in a bucket in the same region.
5. **Downloading from YouTube is fragile.** Use the Phase 2 recipe: one worker, throwaway cookies, 30–60 s sleeps, and a circuit breaker that stops on a 429 error or bot check.

### Current baseline numbers (pirata Run 1, val, 854 clips)

| metric | constant baseline | Qwen2.5-VL-7B Run 1 |
|---|---|---|
| tag F1 | 0.108 | 0.190 |
| starting position (23 classes) | 0.250 | 0.373 |
| footage type | 0.671 | 0.863 |
| outcome | 0.514 | 0.508 (no better than constant) |
| credit | 0.624 | 0.621 (no better than constant) |

The clip-level problem is far from solved. A 7B VLM trained for half an epoch gets starting position right only 37% of the time. This is the bar for everything below.

---

## Phase 0: Foundations and data (about 1–2 weeks)

### 0.1 Port the data, not the database
- The source is the local Docker container `pirata-db-1`: image `pirata-db:16-pgvector`, volume `pirata_pgdata`, bound to `127.0.0.1:5432`, database and user `pirata`. Verified 2026-12-08:
  - `match_clips`: 14,410 rows from 1,800 videos
  - `match_clip_tags`: 22,426 links, every clip tagged
  - `match_clip_facts`: 14,410 rows
  - `tags`: 153
  - `position_transitions`: 954
- Write `ingest/export_from_pirata.py`. It connects read-only (`docker start pirata-db-1`, then `psql`/`psycopg` on localhost) and exports only `match_clips`, `match_clip_tags`, `match_clip_facts`, tags with synonyms, the transition tables, the knowledge graph and the v2 split, as Parquet and JSON, into `data/pirata/` (git-ignored). Exporting once keeps commentator independent of the container.
- **Do not copy the pirata SQL dump or the volume.** Both contain the `users` table with password hashes.
- Keep `TEST_LOCK.json` and verify its sha256 on load. Test clips are never used for training or tuning.

### 0.2 Label schema v1
- **Positions:** derived from pirata's position-category tags plus the 23 `starting_position` classes, collapsed to a core set of about 15 with a holder (A or B):
  - standing
  - closed guard
  - open guard
  - half guard
  - butterfly
  - leg entanglement (ashi garami, 50/50, saddle)
  - side control
  - north-south
  - knee on belly
  - mount
  - back control
  - turtle
  - front headlock
  - scramble
  - unknown
- Keep the full pirata slugs as fine-grained sub-labels.
- **Events:** takedown or snap-down, guard pull, sweep or reversal, guard pass, mount, back take, leg entry, submission attempt (by type), escape, tap, reset or out-of-bounds.
- Map pirata's outcome values (`SUBMITTED / ADVANCED / DEFENDED / REVERSED / STALLED`) and credit values onto these events.

### 0.3 Re-acquire video
- Port `fetch-clip-frames.py` as `ingest/fetch.py`, but keep **full matches** (at least 720p if available) rather than 8 frames per clip. Perception needs continuous video.
- Priority order:
  1. the val-split videos (99)
  2. a sample of train videos (about 200, chosen for a gi/no-gi mix and less-busy broadcast)
  3. test-split videos, used only for the final sealed evaluation
- Storage is about 0.5–1 GB per match at 720p. Budget about 300 GB, or about 1 TB on a GPU box / R2.
- **Rights:** this is copyrighted footage downloaded for private research. Keep it private. A commercial product would need licensed footage or your own recordings.

### 0.4 Dense evaluation set (the one big new labelling job)
- Pirata's notes cover only highlights. To measure a *continuous* commentator, fully label:
  - **10 val-split matches** (dev set)
  - **5 test-split matches** (sealed)
- **Bootstrap the labelling.** Place pirata's notes and tags at their timestamps as anchor points. Have an LLM propose position segments between them. A human then corrects the proposals in CVAT or Label Studio. Expect this to roughly halve the labelling time.
- Metrics, in `eval/` and built on pirata's `eval-match-caption.py`:
  - **Position:** frame accuracy, macro-F1, holder accuracy, segment edit score.
  - **Events:** precision and recall with a ±2 s window.
  - **Score:** final-score accuracy.
  - **Clip level:** the pirata val metrics (tag F1, starting position, outcome, credit), so every model also reports on 854 val clips.
  - **Commentary:** factual errors per minute, plus a human readability rating.
  - Every metric is reported with video-level bootstrap confidence intervals and the constant baseline beside it.

**Progress (8 Dec 2026):**
- **Matches chosen.** `eval/dense_set.py` picks them deterministically from metadata only. The dev list is `eval/dense_set.json`: 2 ADCC, 4 sub-only (WNO, Polaris), 3 IBJJF no-gi and 1 wrestling match, each 5–20 min.
  - Many pirata videos are whole event streams, so the rule takes single-match videos: athlete names known, at least 5 pirata clips, at most 30 min of clip span, one per source group.
  - The 5 test matches were drawn once by the same rule into `data/pirata/sealed/dense_test.json`. Only their sha256 is tracked.
  - **Gap:** no gi match. Val's gi footage is unnamed event streams, so gi gets measured only through the clip-level metrics.
- **Metrics built.** `eval/dense.py` covers position accuracy, macro-F1, holder accuracy, segment edit score, event precision and recall within ±2 s, and final score and winner. All come with match-level bootstrap CIs and a train-derived constant baseline: all `standing`, no events.
- **Anchors written.** `eval/dense_anchors.py` writes each dev match's pirata notes, tags, mapped core positions and suggested events to `data/dense/anchors/`. These are the labeller's starting points.
- **Videos downloaded (9 Dec).** `ingest/fetch.py` got 96 of 99 val videos (20 GB), including all 10 dev matches. It uses cookies, the bgutil PO-token container, and the project's pinned yt-dlp. One video is gone (copyright claim) and two are unavailable.
- **Drafts proposed (9 Dec).** `eval/dense_propose.py` sends 1 fps frames in 60 s windows to Claude Opus 5.5 (medium effort), with the overlapping pirata notes and the previous window's end state.
  - All 10 dev matches have valid timeline.v1 drafts in `data/dense/proposals/`: 55–110 segments and 7–46 events each, for $14.5 in total.
  - The draft's position near the start of each pirata clip matches the anchor's mapped position for 74 of 103 anchors. Most misses are pirata's coarse text heuristic, e.g. a rear body lock mapped to `standing`.
  - These are drafts. Because they come from Claude and pirata, a Claude-based pipeline must not be scored on them before a human has corrected them.
- **Labelling tool: ELAN (9 Dec).** We chose ELAN, a free desktop annotator from the MPI, over CVAT and Label Studio.
  - **Why not the others:** CVAT labels boxes frame by frame and has no native start/end segments. Label Studio's TimelineLabels has no documented way to attach a holder or fine label to each segment.
  - **What ELAN gives us:** aligned tiers under the video, a drop-down vocabulary per tier, and an open XML format.
  - **Converter:** `timeline/elan.py` moves files between the two formats. Export turns drafts into `data/dense/elan/*.eaf`; it never overwrites a corrected file. Import turns those files back into checked timeline.v1 in `data/dense/gold/`.
  - **Tiers:**
    - `position` holds values like "half_guard B".
    - `fine` holds the pirata slug.
    - `events` holds values like "sweep A".
    - `event_detail` holds the technique slug.
    - `athletes`, `check` (low-confidence draft labels) and `pirata` (the clip notes) are read-only hints.
  - **Round-trip:** lossless on all 10 drafts.
- **Still to do:** correct the 10 drafts in ELAN, then import them as gold.

### 0.5 Repo scaffolding
- Python 3.11+ with `uv`, plus `ffmpeg`.
- Folders: `ingest/`, `baseline/`, `perception/`, `positions/`, `events/`, `scoring/`, `narration/`, `eval/`, `schemas/`, `data/` (git-ignored).
- Port code from pirata rather than calling into it. Pirata is a Node web app, so this repo stays a standalone Python ML project.

**Exit criteria:** data exported with the split verified, schema v1 frozen, val videos downloaded, 10 dev matches labelled densely, and `eval/` reproduces the pirata Run 1 val numbers from its saved predictions.

---

## Phase 1: Frontier video-LLM baseline (about 1 week)

Pirata tested only a fine-tuned 7B model. The open question is how much a frontier multimodal model gets **zero-shot or few-shot**.

### 1.1 Clip level (on the 854 pirata val clips)
- Use the same 8 frames per clip (already extracted). Ask for pirata's target JSON: `starting_position, tags, outcome, credit, note`.
- Few-shot examples come from train notes, retrieved by tag similarity with pirata's bge-small embeddings.
- Try two input modes, and use whichever scores better on val:
  - **A:** frames sent to a frontier image LLM (e.g. Claude).
  - **B:** a native-video model on the re-downloaded clip.
- Compare with Run 1 using identical metrics and confidence intervals. This takes about a day once the frames and eval harness are in place.

**Results (8 Dec 2026, mode A, 841 val clips with frames, 96 videos).** All runs use the same prompt: tag vocabulary plus 10 fixed train examples (no retrieval yet), unconditioned. Value, with 95% CI for the new runs. Predictions and configs are in `out/baseline/`.

| Metric | Constant | Run 1 (pirata) | Qwen3-VL-8B (local) | Qwen3-VL-30B-A3B (RunPod) | Claude Opus 5.5, medium |
|---|---|---|---|---|---|
| tag F1 | 0.108 | 0.190 | 0.136 | 0.136 | **0.270** (0.239–0.318) |
| note ROUGE-L | **0.247** | 0.232 | 0.210 | 0.220 | 0.205 |
| footage_type | 0.671 | 0.863 | 0.866 | 0.855 | **0.870** |
| starting_position | 0.250 | 0.373 | 0.264 | 0.274 | **0.407** (0.352–0.482) |
| outcome | **0.514** | 0.508 | 0.379 | 0.435 | 0.329 |
| credit | **0.624** | 0.621 | 0.621 | 0.620 | 0.346 |
| Cost / time | - | - | free, 4.3 h | $0.33, 9 min | about $13, 10 min |

- **Claude is the only model to move tags and starting position clearly.** Its tag F1 is above Run 1's. Both Qwen models collapse toward a template: credit "ATTACKER" for nearly every clip and armbar everywhere. The 8B model also over-predicts mount.
- **Outcome and credit fail for every model, and Claude scores worst.** The labels don't measure what Claude reads off the frames. Claude predicts STALLED 219 times (gold: 11) and NEITHER 422 times (gold: 41). It sees an exchange that hasn't resolved by the last frame, while pirata's notes describe how the clip's moment ended. It also predicts SUBMITTED for only 29 of 95 submissions, since a tap often falls outside the 8 sampled frames.
- **Outcome prompt v2 (`--outcome-prompt v2`, first 200 val clips, $3.19).** v2 states how pirata's labels were made: from the note, on the focus technique, with DEFENDED -> COUNTER, plus train base rates. Same 200 clips:
  - Outcome rose from 0.310 to 0.425 and credit from 0.275 to 0.495. The constant baseline is 0.465 and 0.545.
  - The predicted mix now matches train, but accuracy is only a little above what that mix gives by chance (about 0.39 for outcome).
  - The 8 frames carry little signal about how an exchange ends, so no full v2 run.
- **16 frames instead of 8 (`--frames 16`, same 200 clips, prompt v2, $5.23).** `../bjj-coach` has all 16 frames per clip; pirata's 8 are a byte-identical subset, so only frame density changes.
  - Tag F1 rose from 0.227 to 0.270, and starting position from 0.435 to 0.445.
  - Outcome rose from 0.425 to 0.445 and credit from 0.495 to 0.500, both still below the constant baseline (0.465 and 0.545).
  - Submissions caught fell from 5 of 20 to 3 of 20.
  - **Doubling the frame rate (one frame about every 0.6 s) does not recover outcome.** Outcome stays a Phase 3/4 output, derived from the position timeline and the event detectors, not predicted per clip.
- **Video re-acquisition (`ingest/fetch.py`, 8 Dec 2026).** YouTube answered the first anonymous request with "Sign in to confirm you're not a bot". Per pirata's recipe, downloads need a throwaway account's youtube.com cookies, in `~/.config/yt-dlp/youtube-cookies.txt` or `YTDLP_COOKIES`.
- **Next on val (allowed, test stays sealed):**
  - Give the label definitions and train base rates for outcome and credit in the prompt.
  - Retrieve few-shot examples by tag similarity instead of using fixed examples.
  - Try mode B (native video) on a subset.

### 1.2 Whole-match level (on the 10 dense dev matches)
- Split the match into 30–60 s chunks, each with about 5 s overlap with the next.
- Shot detection (PySceneDetect) removes replays and crowd shots.
- The model returns `timeline.json` chunks, which are stitched together.
- Context sent with each chunk: athlete names (from pirata's title parser), ruleset, and the previous chunk's final state.
- Narrate from the stitched timeline (Phase 5 v0).

### Decision gate
- **If the frontier model clearly beats Run 1 and comes close on dense positions:**
  - Lean on it for perception.
  - Invest in prompting, retrieval and verification.
  - Treat Phases 2–3 as targeted fixes, not a rebuild.
- **If it is coarse but unreliable on positions, who holds them, or timing (likely):** build Phases 2–4, and keep the LLM as narrator and second opinion.
- Either way, the frontier model's outputs on train clips can become **distillation targets** for a cheaper local VLM. Do this only if it beats Run 1 on val.

---

## Phase 2: Perception (about 4–6 weeks)

### 2.1 Shots and broadcast clean-up (needed, because most of the data is broadcast)
- Detect shot boundaries.
- Classify each shot: replay (graphics wipe, slow motion), close-up, wide shot, or crowd/other.
- Process only live wide and medium shots. Close-ups get low confidence.
- Read the scoreboard region with OCR (PaddleOCR) when one is present. See 4.4.

### 2.2 Detection, instance masks and athlete filtering
- YOLO, e.g. pirata's `yolov8n.pt` as a starting point; upgrade to the v11-m or l **segmentation** models (`-seg`).
- **Instance masks are the main per-athlete representation, not boxes.** When two grapplers are tangled together, their boxes overlap almost entirely and carry little information. Masks still separate the bodies. Where YOLO masks merge the pair into one blob, refine them with SAM2, prompted by the previous frame's masks or keypoints.
- Downstream stages (tracking, pose crops, Phase 3 features) take masks as input. Mask-derived features such as overlap area, contact boundary length and relative mask centroids are cheap position cues in their own right.
- Pick the two athletes and drop the referee and crowd: largest overlapping pair near the centre of the mat, plus a small classifier for "athlete or not".

### 2.3 Tracking with exactly two identities
- BoT-SORT or ByteTrack, plus appearance re-ID (OSNet embeddings and colour histograms of shorts, rash guard or gi). Compute the colour histograms over each athlete's mask, not the box, so the opponent's body doesn't contaminate them.
- Motion-only trackers (plain ByteTrack, as used in fixed-camera racket-sport systems) are not enough here. The athletes are tangled for most of a match and swap IDs constantly. Appearance plus the two-person constraint does the real work. Measure the swap rate with and without re-ID on the dev matches.
- SAM2's video mode (mask propagation with memory) is an alternative tracker. Compare it against BoT-SORT+re-ID on ID swaps per minute.
- Assign identities globally across the whole match with a two-person constraint. Smooth offline using look-ahead to fix ID swaps.
- Link identities to names using the order of names in the title, plus the first wide shot. Fall back to "athlete in black shorts".

### 2.4 Pose
- RTMPose or ViTPose (whole-body, for grips, hooks and feet), keeping per-keypoint confidence.
- Fine-tune on about 1–2k hand-corrected grappling frames, sampled from pirata clips tagged with entangled positions (leg entanglements, back control, scrambles).
- 3D (4DHumans, WHAM, Multi-HMR) is an optional add-on. Keep it only if it measurably helps Phase 3.

**Lesson 3 applies:** pose goes downstream as features. It is never drawn onto the frames sent to the VLM.

### 2.5 Mat mapping (optional)
- Map image coordinates to mat coordinates (a homography from the mat edges and the competition-area border), so we can detect out-of-bounds restarts and show where on the mat the action happens.
- Fixed-camera sports compute this once. Broadcast footage pans, zooms and cuts, so here it must be re-estimated per shot (2.1), with camera motion tracked inside a shot. Only build it if a downstream consumer needs it (out-of-bounds or stalling events, heatmaps).

**Exit criteria:** fewer than 1 ID swap per minute on the dev matches, acceptable keypoint accuracy (PCK) on the grappling subset, and a whole match processed offline in under 15 minutes on one GPU.

---

## Phase 3: Position classifier (about 3–4 weeks)

### 3.1 Supervision sources, from strongest to weakest
1. The dense dev labels (Phase 0.4), used only for evaluation and calibration.
2. **ViCoS BJJ Positions Dataset**: about 120k frames, 18 classes, licensed CC BY-NC-SA. Use it for pre-training only; it is gi sparring from fixed cameras.
3. **Pirata clip-level weak labels:** `starting_position` for the first seconds of each of about 12k train clips, and position tags as "appears somewhere in the clip". Train with **multiple-instance learning**, where a clip is labelled positive for a position if it appears in any frame.
4. Pseudo-labels: run the frontier LLM from Phase 1 on train clips, kept only where it agrees with the pirata tags.

### 3.2 Model
- **Features:** two-person pose features (relative position normalised to the pair, hip heights, leg-to-torso contacts for guard, hooks and entanglements) plus a crop embedding (DINOv2 or SigLIP).
- **Temporal model:** a TCN, a small transformer, or ST-GCN over a two-person skeleton graph.
- **Decoding:** an HMM or CRF with Viterbi decoding, using **pirata's `position_transitions` as the transition prior**. This is a direct reuse, and it removes impossible jumps and flicker.
- Who holds the position is a separate head with its own metric. Errors there are the most damaging for scoring and commentary.

**Exit criteria:** on the dev matches, position macro-F1 is clearly above both the constant baseline and the Phase 1 LLM, with non-overlapping confidence intervals. On the 854 val clips, starting position is above 0.373 (Run 1).

---

## Phase 4: Events and scoring (about 2–3 weeks)

### 4.1 Events from state changes
- Bottom player ends up on top = sweep or reversal.
- Top player goes from guard to side control, north-south, mount or knee on belly = pass.
- Standing to ground, not by a guard pull = takedown.
- Plus back takes, mounts and leg entries.

### 4.2 Ruleset-pluggable scoring engine (pure, deterministic, unit-tested)
- **IBJJF:** takedown 2, sweep 2, knee on belly 2, pass 3, mount 4, back 4. Positions must be held 3 s.
- **ADCC:** no points in the first half of regulation, different values, negative points for pulling guard. The details have to be verified against the current ADCC rulebook.
- Implemented in `scoring/` (rules as data in `scoring/rules.py`). Every value not yet checked against an official rulebook is listed in its ruleset's `unverified` field. ADCC values come from FloGrappling's 2024 summary; the IBJJF penalty ladder and tie-break come from the 2013 rulebook.
- **Submission-only / EBI-style:** no points. Overtime rules handled separately.
- Each match picks its ruleset from the event name, which pirata's title parser extracts.

### 4.3 Learned detectors
- **Submission attempts:** start with the 4–6 most common pirata submission tags. Train on clips with those tags, using the clip windows as weak temporal labels.
- **Taps:** combine evidence (hand-slap motion, referee stop, match ending, scoreboard), and say so with hedged wording.
- **Outcome and credit:** pirata's `match_clip_facts` gives the labels. Note that Run 1 could not beat the constant baseline here, so these labels on their own are not enough.

### 4.4 Scoreboard OCR as free supervision
- Flo, PGF and IBJJF broadcasts show the score. A change in the score is a timestamped scoring event, available across hundreds of pirata videos without any hand labelling.

**Exit criteria:** event recall of at least 0.8 within ±2 s for sweeps, passes and takedowns, and final score correct in at least 70% of dev matches where a ruleset with points applies.

---

## Phase 5: Narration (about 1–2 weeks, starting alongside Phase 1)

- **Input:** `timeline.json` plus metadata: athlete names, event, year, division, and athlete ratings from pirata's `athlete-ratings.py`.
- **Style source:** pirata's 14k notes are expert, technical, single-exchange descriptions in the right vocabulary. Retrieve similar notes by tag as few-shot style examples. Fine-tuning a narrator is possible later, but retrieval comes first.
- **Modes:**
  - live-style play-by-play
  - post-match summary
  - coach's breakdown: time in each position, what worked, missed chances; this can link to pirata's instructional library for "how to do this"
- **Faithfulness:**
  - The narrator may state only facts that appear in the timeline.
  - Low-confidence items get hedged language.
  - An LLM-as-judge pass checks each claim against the timeline.
  - Lesson 2 applies: ROUGE against the notes is not the measure of quality.
- Optional: text-to-speech, muxed into an annotated video.
- Optional: Spanish output, using pirata's es-glossary.

---

## Phase 6: Integration and the data loop (about 2–3 weeks)

- **CLI:** `commentator run <file-or-youtube-url> --ruleset auto`. It produces `timeline.json`, `score.json`, `commentary.md`, and an annotated MP4.
- **Hybrid check:** segments with low confidence or disagreement are sent to the frontier LLM for a second opinion.
- **Review UI:**
  - scrub the video alongside the timeline and correct labels
  - corrections become training data
  - corrected exchanges can be written back to pirata as new `match_clips`, flagged as model-assisted so they are never mixed into the human-only evaluation data
- **Pirata integration:** pirata becomes the viewer. Show commentary next to match clips, and link positions to instructional segments.

---

## Phase 7: Stretch goals

- Near-real-time streaming commentary (causal smoothing, 2–5 s latency).
- Multiple camera angles and replay alignment.
- Athlete analytics across pirata's 1,800 videos: preferred entries, pass success, where each athlete gets swept.
- Synthetic training data: SMPL grappling rendered with simulated gis via NeDO, only if a specific gap shows up.

---

## Data contract: `schemas/timeline.v1.json`

```json
{
  "match": {"source": "youtube:tGgQU2ghBvk", "fps": 30, "ruleset": "adcc",
            "athletes": {"A": {"name": "...", "appearance": "black shorts"}, "B": {"name": "...", "appearance": "white rashguard"}}},
  "shots": [{"start": 0.0, "end": 41.2, "kind": "live_wide"}],
  "positions": [{"start": 12.4, "end": 31.0, "position": "half_guard", "fine": "knee-shield", "holder": "B", "confidence": 0.82}],
  "events": [{"t": 31.0, "type": "sweep", "actor": "B", "confidence": 0.84, "points": 2, "source": "rule:bottom->top"}],
  "score": {"A": {"points": 0, "advantages": 0, "penalties": 0}, "B": {"points": 2, "advantages": 0, "penalties": 0}}
}
```

Validate this at every boundary between stages. Position and tag values must be slugs from pirata's tag vocabulary.

Implemented: the schema is `schemas/timeline.v1.json`, with a made-up worked example in `schemas/examples/`. `timeline.check(doc, vocab)` runs the schema plus the checks it can't express (time order, overlaps, holders, pirata vocabulary, stored score equal to the engine's). `timeline.score_timeline(doc)` fills in points, score and result. Core positions are snake_case; `fine` and `detail` hold pirata kebab-case slugs. What `holder` means for each core position is defined in `timeline/positions.py`.

---

## Timeline overview

| Phase | Duration | Depends on | Key output |
|---|---|---|---|
| 0 Foundations and data | 1–2 wk | — | Exported pirata data, video, dense dev set, eval |
| 1 Frontier LLM baseline | 1 wk | 0.1 (clip level); 0.4 (whole-match) | Clip and whole-match numbers against Run 1 |
| 2 Perception | 4–6 wk | 0.3 | Shots, two tracked athletes, poses |
| 3 Position classifier | 3–4 wk | 2 (ViCoS pre-training can start earlier) | Position timeline |
| 4 Events and scoring | 2–3 wk | scoring engine: any time; detectors: after 3 | Events, score |
| 5 Narration | 1–2 wk | runs alongside 1 | Commentary |
| 6 Integration | 2–3 wk | 4 | CLI, overlay video, review UI |

About 3.5–4.5 months for one engineer. The clip-level frontier-LLM comparison can be done in the **first week**, because the frames and labels already exist.

## Main risks

| Risk | Mitigation |
|---|---|
| Fooling ourselves again (repeat of pirata Phases 8–21) | Sealed test via `TEST_LOCK.json`, tuning on val only, confidence intervals, constant baselines, one final test run logged |
| Videos disappearing from YouTube or blocked downloads | Download the dev and test videos first and archive them privately; use the anti-block recipe |
| Weak labels are sparse and clip-level | Multiple-instance learning, LLM pseudo-labels filtered by tags, scoreboard OCR, review-UI loop |
| ViCoS (gi, fixed camera) does not match the data (no-gi broadcast) | Use it only for pre-training; fine-tune on pirata-derived labels |
| Most footage is broadcast | Shot and replay classifier in Phase 2.1 |
| Entangled athletes: boxes overlap, 2D pose fails, motion trackers swap IDs | Instance masks (2.2), mask-based appearance re-ID with a two-person constraint (2.3), pose fine-tuned on entangled frames (2.4) |
| Outcome and credit not learnable from 8 frames (Run 1) | More frames and dense temporal context; derive from the position timeline rather than predicting directly |
| Licensing (YouTube footage, ViCoS non-commercial) | Private R&D only; licensed or self-filmed footage before any commercial use |

## Immediate next steps

1. `ingest/export_from_pirata.py`: export clips, tags, facts, transitions and the split; verify `TEST_LOCK.json`.
2. Port `eval-match-caption.py`, and confirm it reproduces Run 1's val numbers from `out/match_v2_run1/preds_val.jsonl`.
3. Run the **clip-level frontier-LLM baseline on the 854 val clips** using the existing 8-frame tarball. This gives the first decision signal within days.
4. Freeze the schema v1 mapping from pirata tags to the core position set.
5. Download the 99 val-split videos in full, and start bootstrapped dense labelling of 10 of them.
