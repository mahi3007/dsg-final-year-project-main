"""Conversation/speaker-disjoint dataset curation, inventory reporting, and 16kHz audio caching."""

from __future__ import annotations

import glob
import hashlib
import io
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
import soundfile as sf
import yaml
from scipy.signal import resample_poly

from .metrics import normalize_text


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_DIR = PROJECT_ROOT / "results"
AUDIO_CACHE_DIR = RESULTS_DIR / "audio_cache_16k"
TARGET_SR = 16000


def load_experiment_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load configs/experiment.yaml."""
    path = Path(config_path) if config_path else (PROJECT_ROOT / "configs" / "experiment.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_audio_root(cfg: dict[str, Any] | None = None) -> Path | None:
    """Resolve the dsg_ctta_audio_only root directory across local, Drive, or Kaggle mounts."""
    env_root = os.environ.get("UA_DSG_AUDIO_ROOT")
    if env_root:
        p = Path(env_root)
        if p.exists():
            return p

    candidates: list[Path] = [PROJECT_ROOT / "dsg_ctta_audio_only"]
    if cfg is not None:
        roots = cfg.get("data", {}).get("stream", {}).get("external_audio_search_roots", [])
        candidates.extend(Path(r) for r in roots)
    else:
        candidates.extend([
            Path("/content/drive/MyDrive/dsg_ctta_audio_only"),
            Path("/content/dsg_ctta_audio_only"),
            Path("/kaggle/input/dsg-ctta-audio-only"),
            Path("/kaggle/input/dsg_ctta_audio_only"),
        ])

    # Handle Kaggle nested mount where archive unpacks under /kaggle/input/<dataset>/dsg_ctta_audio_only
    for kbase in (Path("/kaggle/input"), Path("/content")):
        if kbase.exists():
            for child in sorted(kbase.iterdir()):
                if child.is_dir():
                    if (child / "audio" / "stage6m" / "cohort3_reconciled_assets").exists():
                        candidates.append(child)
                    nested = child / "dsg_ctta_audio_only"
                    if nested.exists():
                        candidates.append(nested)

    for c in candidates:
        if c.exists():
            return c
    return None


def resolve_cv27_dir(cfg: dict[str, Any] | None = None) -> Path | None:
    """Resolve exact unexposed Common Voice 27 audio directory across local/Colab/Kaggle."""
    env_cv27 = os.environ.get("UA_DSG_CV27_DIR")
    if env_cv27:
        p = Path(env_cv27)
        if p.exists():
            return p

    default_rel = "dsg_ctta_audio_only/audio/stage6m/cohort3_reconciled_assets"
    local_rel = default_rel
    if cfg is not None:
        local_rel = cfg.get("data", {}).get("stream", {}).get("local_cv27_dir", default_rel)
        direct = PROJECT_ROOT / local_rel
        if direct.exists():
            return direct
        if local_rel != default_rel:
            # Explicit custom local_cv27_dir was configured and missing; do not fall back to default local dir
            return None

    root = resolve_audio_root(cfg)
    if root is not None:
        cand = root / "audio" / "stage6m" / "cohort3_reconciled_assets"
        if cand.exists():
            return cand

    for kbase in (Path("/kaggle/input"),):
        if kbase.exists():
            for cand in sorted(kbase.glob("*/cohort3_reconciled_assets")):
                if cand.is_dir():
                    return cand
    return None


def resolve_audio_path(path: str | Path, cfg: dict[str, Any] | None = None) -> Path:
    """Resolve an audio path across local workspace directories and mounted Colab/Kaggle volumes."""
    p = Path(path)
    if p.exists():
        return p
    cv27_dir = resolve_cv27_dir(cfg)
    audio_root = resolve_audio_root(cfg)
    candidates = [
        PROJECT_ROOT / p,
        AUDIO_CACHE_DIR / p.name,
        PROJECT_ROOT / "dsg_ctta_audio_only" / "audio" / "stage6m" / "cohort3_reconciled_assets" / p.name,
        PROJECT_ROOT / "dsg_ctta_audio_only" / "primary" / "audio" / p.name,
        ARTIFACTS_DIR / "sentinel_audio" / p.name,
    ]
    if cv27_dir is not None:
        candidates.append(cv27_dir / p.name)
        if p.suffix.lower() == ".npy":
            candidates.append(cv27_dir / f"{p.stem}.mp3")
    if audio_root is not None:
        candidates.append(audio_root / "primary" / "audio" / p.name)
        if p.suffix.lower() == ".npy":
            candidates.append(audio_root / "primary" / "audio" / f"{p.stem}.wav")
    for c in candidates:
        if c.exists():
            return c
    return p


def sha256_file(path: str | Path, chunk_size: int = 65536) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def decode_audio_bytes(raw_bytes: bytes, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int, float]:
    """Decode raw encoded audio bytes to mono float32 at target_sr."""
    data, orig_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    dur_s = float(len(data) / max(1, orig_sr))
    if orig_sr != target_sr and len(data) > 0:
        data = resample_poly(data, target_sr, orig_sr).astype(np.float32)
    return data, int(orig_sr), dur_s


def load_and_resample_audio(path: str | Path, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int, float]:
    """Decode audio file, convert to mono float32, resample to 16 kHz, return (audio, orig_sr, duration_s)."""
    resolved = resolve_audio_path(path)
    if resolved.suffix.lower() == ".npy":
        arr = np.load(str(resolved)).astype(np.float32)
        return arr, target_sr, float(len(arr) / target_sr)
    data, orig_sr = sf.read(str(resolved), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    dur_s = float(len(data) / max(1, orig_sr))
    if orig_sr != target_sr and len(data) > 0:
        data = resample_poly(data, target_sr, orig_sr).astype(np.float32)
    return data, int(orig_sr), dur_s


def load_cached_waveform(
    clip_id: str,
    filepath: str | Path,
    cache_dir: Path = AUDIO_CACHE_DIR,
    target_sr: int = TARGET_SR,
) -> np.ndarray:
    """Load 16 kHz mono waveform from disk .npy cache, populating cache on miss."""
    safe_id = re.sub(r'[<>:"/\\|?*]', "_", str(clip_id))
    npy_path = cache_dir / f"{safe_id}.npy"
    if npy_path.exists():
        return np.load(str(npy_path)).astype(np.float32)
    cache_dir.mkdir(parents=True, exist_ok=True)
    audio, _, _ = load_and_resample_audio(filepath, target_sr=target_sr)
    np.save(str(npy_path), audio.astype(np.float32))
    return audio


def load_exposed_registry(cfg: dict[str, Any] | None = None) -> dict[str, set[str]]:
    """Identify all speakers, conversations, and clip IDs exposed in prior runs."""
    if cfg is None:
        cfg = load_experiment_config()

    refs_rel = cfg["data"]["edacc"].get("exclude_exposed_refs", "artifacts/sentinel_refs.csv")
    refs_path = PROJECT_ROOT / refs_rel
    exposed_all_speakers: set[str] = set()
    exposed_edacc_speakers: set[str] = set()
    exposed_edacc_convs: set[str] = set()

    if refs_path.exists():
        refs = pd.read_csv(refs_path)
        exposed_all_speakers = set(refs["speaker_id"].astype(str))
        ed_mask = refs["corpus_src"].astype(str) == "edacc"
        exposed_edacc_speakers = set(refs.loc[ed_mask, "speaker_id"].astype(str))
        exposed_edacc_convs = {s.rsplit("-", 1)[0] for s in exposed_edacc_speakers}

    man_rel = cfg["data"]["stream"].get("exclude_exposed_manifest", "artifacts/manifest_2000.csv")
    man_path = PROJECT_ROOT / man_rel
    exposed_stream_clips: set[str] = set()
    if man_path.exists():
        man = pd.read_csv(man_path)
        exposed_stream_clips = set(man.loc[man["split"] == "stream", "clip_id"].astype(str))

    return {
        "exposed_all_speakers": exposed_all_speakers,
        "exposed_edacc_speakers": exposed_edacc_speakers,
        "exposed_edacc_convs": exposed_edacc_convs,
        "exposed_stream_clips": exposed_stream_clips,
    }


class _HttpRangeFile(io.RawIOBase):
    """Lightweight seekable HTTP Range reader for Parquet column projection."""

    def __init__(self, url: str, size: int, sess: requests.Session):
        self.url = url
        self.size = size
        self.pos = 0
        self.sess = sess

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n == -1:
            n = self.size - self.pos
        if n <= 0 or self.pos >= self.size:
            return b""
        end = min(self.size - 1, self.pos + n - 1)
        resp = self.sess.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=30)
        data = resp.content
        self.pos += len(data)
        return data

    def readinto(self, b: bytearray | memoryview) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def fetch_edacc_metadata_inventory(
    repo_id: str = "edinburghcstr/edacc",
    cache_path: Path | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch metadata-only columns across all EDACC validation and test shards."""
    if cache_path is None:
        cache_path = RESULTS_DIR / "edacc_metadata_inventory.parquet"
    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    from huggingface_hub import HfApi, hf_hub_url

    api = HfApi()
    shards = [s.rfilename for s in api.dataset_info(repo_id).siblings if s.rfilename.endswith(".parquet")]

    def _fetch_shard(rf: str) -> pd.DataFrame:
        sess = requests.Session()
        url = hf_hub_url(repo_id, rf, repo_type="dataset")
        h = sess.head(url, allow_redirects=True, timeout=20)
        pf = pq.ParquetFile(_HttpRangeFile(h.url, int(h.headers["Content-Length"]), sess))
        df = pf.read(columns=["speaker", "text", "accent", "raw_accent", "gender", "l1"]).to_pandas()
        df["hf_split"] = "validation" if "validation-" in rf else "test"
        df["shard"] = rf
        df["shard_row"] = np.arange(len(df), dtype=np.int64)
        return df

    with ThreadPoolExecutor(max_workers=8) as ex:
        parts = list(ex.map(_fetch_shard, shards))

    ed = pd.concat(parts, ignore_index=True)
    ed["speaker_id"] = ed["speaker"].astype(str)
    ed["conv_id"] = ed["speaker_id"].str.rsplit("-", n=1).str[0]
    ed["clip_id"] = "edacc_" + ed["hf_split"] + "_" + ed["speaker_id"] + "_" + ed["shard"].str.extract(r"(\d+)-of-")[0] + "_" + ed["shard_row"].astype(str)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ed.to_parquet(cache_path, index=False)
    return ed


def clean_edacc_reference(text: Any) -> str:
    """Clean EDACC transcript: discard IGNORE markers, strip <...> tags, normalize."""
    if not isinstance(text, str):
        return ""
    if "IGNORE" in text.upper():
        return ""
    return normalize_text(text)


def map_edacc_accent_stratum(accent: str, cfg: dict[str, Any]) -> str | None:
    """Map linguist-standardized EDACC `accent` field (never `l1`) to broad accent strata."""
    ed_cfg = cfg["data"]["edacc"]
    excluded = set(ed_cfg.get("exclude_accents", []))
    if accent in excluded or not isinstance(accent, str) or not accent.strip():
        return None
    stratum_map = ed_cfg.get("stratum_map", {})
    return stratum_map.get(accent, ed_cfg.get("default_stratum", "ExpandingCircle_L2"))


def assign_conversations_to_partitions(
    elig_df: pd.DataFrame,
    strata: list[str],
) -> dict[str, str]:
    """Deterministically assign entire dyadic conversations to canary_sentinel vs test_heldout.

    Both participants in a conversation stay together in the same partition, balancing
    independent speaker counts across strata.
    """
    convs = sorted(elig_df["conv_id"].unique().tolist())
    conv_vecs = {
        cid: cdf.groupby("stratum")["speaker_id"].nunique().to_dict()
        for cid, cdf in elig_df.groupby("conv_id")
    }
    # Assign rarest strata first for optimal balance
    rarity_order = sorted(strata, key=lambda s: sum(v.get(s, 0) for v in conv_vecs.values()))
    order = sorted(
        convs,
        key=lambda c: tuple(conv_vecs[c].get(s, 0) for s in rarity_order) + (c,),
        reverse=True,
    )

    conv_to_part: dict[str, str] = {}
    sent_spks = {s: 0 for s in strata}
    test_spks = {s: 0 for s in strata}

    for cid in order:
        vec = conv_vecs[cid]
        s_need = sum(vec.get(s, 0) / (sent_spks[s] + 0.5) for s in strata)
        t_need = sum(vec.get(s, 0) / (test_spks[s] + 0.5) for s in strata)
        if t_need >= s_need:
            conv_to_part[cid] = "test_heldout"
            for s, k in vec.items():
                test_spks[s] += k
        else:
            conv_to_part[cid] = "canary_sentinel"
            for s, k in vec.items():
                sent_spks[s] += k

    return conv_to_part


def _sample_balanced_by_speaker(
    df: pd.DataFrame,
    max_clips: int,
    seed: int,
) -> pd.DataFrame:
    """Sample up to max_clips deterministically while preserving all strata and speakers."""
    if len(df) <= max_clips:
        return df.copy()

    rng = np.random.default_rng(seed)
    strata = sorted(df["stratum"].unique().tolist())
    target_per_stratum = max(1, max_clips // len(strata))
    chosen_indices: list[int] = []

    for g in strata:
        gdf = df[df["stratum"] == g]
        if len(gdf) <= target_per_stratum:
            chosen_indices.extend(gdf.index.tolist())
            continue
        # Round-robin across speakers so every speaker in the stratum contributes evenly
        spk_buckets: dict[str, list[int]] = {}
        for spk, sdf in gdf.groupby("speaker_id"):
            idxs = sdf.index.to_numpy().copy()
            rng.shuffle(idxs)
            spk_buckets[str(spk)] = idxs.tolist()
        spk_keys = sorted(spk_buckets.keys())
        rng.shuffle(spk_keys)
        picked_g: list[int] = []
        while len(picked_g) < target_per_stratum:
            progressed = False
            for spk in spk_keys:
                if spk_buckets[spk]:
                    picked_g.append(spk_buckets[spk].pop(0))
                    progressed = True
                    if len(picked_g) >= target_per_stratum:
                        break
            if not progressed:
                break
        chosen_indices.extend(picked_g)

    # Top up remaining quota if any stratum had fewer than target_per_stratum
    if len(chosen_indices) < max_clips:
        remaining = df.drop(index=chosen_indices).index.to_numpy().copy()
        rng.shuffle(remaining)
        need = min(len(remaining), max_clips - len(chosen_indices))
        chosen_indices.extend(remaining[:need].tolist())

    return df.loc[chosen_indices].sort_values("clip_id").reset_index(drop=True)


def _materialize_edacc_audio_cache(
    selected_df: pd.DataFrame,
    repo_id: str,
    cache_dir: Path = AUDIO_CACHE_DIR,
    target_sr: int = TARGET_SR,
    min_dur: float = 1.2,
    max_dur: float = 12.0,
) -> pd.DataFrame:
    """Download required EDACC shards once and cache 16 kHz .npy waveforms for selected rows."""
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    # Identify which rows are not yet cached in AUDIO_CACHE_DIR
    rows_out: list[dict[str, Any]] = []
    missing_by_shard: dict[str, list[pd.Series]] = {}

    for _, row in selected_df.iterrows():
        safe_id = re.sub(r'[<>:"/\\|?*]', "_", str(row["clip_id"]))
        npy_path = cache_dir / f"{safe_id}.npy"
        if npy_path.exists():
            arr = np.load(str(npy_path))
            dur = float(len(arr) / target_sr)
            if min_dur <= dur <= max_dur:
                rec = row.to_dict()
                rec["filepath"] = str(npy_path)
                rec["duration_s"] = round(dur, 4)
                rows_out.append(rec)
        else:
            missing_by_shard.setdefault(str(row["shard"]), []).append(row)

    for shard_name, shard_rows in sorted(missing_by_shard.items()):
        print(f"      [EDACC] Downloading/reading {shard_name} ({len(shard_rows)} clips)...", flush=True)
        import gc
        import pyarrow as pa

        local_pq = hf_hub_download(repo_id=repo_id, filename=shard_name, repo_type="dataset")
        pf = pq.ParquetFile(local_pq)
        want_map = {int(r["shard_row"]): r for r in shard_rows}
        row_offset = 0
        for rg_idx in range(pf.num_row_groups):
            rg_rows = pf.metadata.row_group(rg_idx).num_rows
            rg_end = row_offset + rg_rows
            local_wants = [idx for idx in want_map if row_offset <= idx < rg_end]
            if local_wants:
                tbl = pf.read_row_group(rg_idx, columns=["audio"]).take([idx - row_offset for idx in local_wants])
                audio_col = tbl.column("audio").to_pylist()
                for pos, global_idx in enumerate(local_wants):
                    r = want_map[global_idx]
                    wav, _, dur = decode_audio_bytes(audio_col[pos]["bytes"], target_sr=target_sr)
                    if not np.isfinite(wav).all() or dur < min_dur or dur > max_dur:
                        continue
                    safe_id = re.sub(r'[<>:"/\\|?*]', "_", str(r["clip_id"]))
                    npy_path = cache_dir / f"{safe_id}.npy"
                    np.save(str(npy_path), wav.astype(np.float32))
                    rec = r.to_dict()
                    rec["filepath"] = str(npy_path)
                    rec["duration_s"] = round(dur, 4)
                    rows_out.append(rec)
                del tbl, audio_col
            row_offset = rg_end
        del pf
        pa.default_memory_pool().release_unused()
        gc.collect()

    return pd.DataFrame(rows_out).sort_values("clip_id").reset_index(drop=True)


def build_edacc_partitions(
    cfg: dict[str, Any],
    profile_name: str,
    run_dir: Path,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build strictly conversation/speaker-disjoint Canary Sentinel and Unseen Held-Out Test splits."""
    run_dir.mkdir(parents=True, exist_ok=True)
    sent_csv = run_dir / "edacc_canary_sentinel.csv"
    test_csv = run_dir / "edacc_test_heldout.csv"
    inv_json = run_dir / "edacc_inventory.json"

    if use_cache and sent_csv.exists() and test_csv.exists() and inv_json.exists():
        sent_df = pd.read_csv(sent_csv)
        test_df = pd.read_csv(test_csv)
        with open(inv_json, "r", encoding="utf-8") as f:
            inv = json.load(f)
        return sent_df, test_df, inv

    ed_cfg = cfg["data"]["edacc"]
    prof = cfg["profiles"][profile_name]
    seed = int(cfg["data"]["seed"])
    exposed = load_exposed_registry(cfg)

    raw_ed = fetch_edacc_metadata_inventory(repo_id=ed_cfg["repo_id"], use_cache=True)

    # Check HF validation vs test overlap explicitly
    val_spks = set(raw_ed[raw_ed["hf_split"] == "validation"]["speaker_id"])
    tst_spks = set(raw_ed[raw_ed["hf_split"] == "test"]["speaker_id"])
    val_convs = set(raw_ed[raw_ed["hf_split"] == "validation"]["conv_id"])
    tst_convs = set(raw_ed[raw_ed["hf_split"] == "test"]["conv_id"])

    # Exclude all exposed speakers AND entire exposed conversations
    elig = raw_ed[
        ~raw_ed["conv_id"].isin(exposed["exposed_edacc_convs"])
        & ~raw_ed["speaker_id"].isin(exposed["exposed_edacc_speakers"])
    ].copy()
    elig["real_ref"] = elig["text"].map(clean_edacc_reference)
    elig["word_count"] = elig["real_ref"].str.split().str.len()
    elig["stratum"] = elig["accent"].map(lambda a: map_edacc_accent_stratum(a, cfg))

    elig = elig[
        (elig["word_count"] >= int(ed_cfg["min_words"]))
        & (elig["stratum"].notna())
    ].reset_index(drop=True)

    strata = sorted(elig["stratum"].unique().tolist())
    conv_to_part = assign_conversations_to_partitions(elig, strata=strata)
    elig["partition"] = elig["conv_id"].map(conv_to_part)
    elig["corpus_src"] = "edacc"

    # Optional shard filter for cpu_pilot (uses exact same canonical 41-conversation partition map)
    pilot_shards = prof.get("pilot_shards")
    elig_profile = elig[elig["shard"].isin(pilot_shards)].copy() if pilot_shards else elig.copy()

    sent_pool = elig_profile[elig_profile["partition"] == "canary_sentinel"].copy()
    test_pool = elig_profile[elig_profile["partition"] == "test_heldout"].copy()

    # Over-sample 1.5x to account for duration filter during audio decode, then trim to exact target
    sent_cand = _sample_balanced_by_speaker(sent_pool, max_clips=int(prof["sentinel_max_clips"] * 1.5), seed=seed)
    test_cand = _sample_balanced_by_speaker(test_pool, max_clips=int(prof["test_max_clips"] * 1.5), seed=seed + 1)

    sent_mat = _materialize_edacc_audio_cache(
        sent_cand,
        repo_id=ed_cfg["repo_id"],
        min_dur=float(ed_cfg["min_duration_s"]),
        max_dur=float(ed_cfg["max_duration_s"]),
    )
    test_mat = _materialize_edacc_audio_cache(
        test_cand,
        repo_id=ed_cfg["repo_id"],
        min_dur=float(ed_cfg["min_duration_s"]),
        max_dur=float(ed_cfg["max_duration_s"]),
    )

    sent_df = _sample_balanced_by_speaker(sent_mat, max_clips=int(prof["sentinel_max_clips"]), seed=seed)
    test_df = _sample_balanced_by_speaker(test_mat, max_clips=int(prof["test_max_clips"]), seed=seed + 1)

    sent_df["split"] = "canary_sentinel"
    sent_df["window"] = 0
    test_df["split"] = "test_heldout"
    test_df["window"] = 0

    cols = [
        "clip_id", "filepath", "speaker_id", "conv_id", "accent", "l1",
        "stratum", "corpus_src", "hf_split", "duration_s", "real_ref", "split", "window",
    ]
    sent_df = sent_df[cols].sort_values("clip_id").reset_index(drop=True)
    test_df = test_df[cols].sort_values("clip_id").reset_index(drop=True)

    # Detailed accent & stratum inventory
    def _part_summary(df: pd.DataFrame) -> dict[str, Any]:
        return {
            "clips": int(len(df)),
            "speakers": int(df["speaker_id"].nunique()),
            "conversations": int(df["conv_id"].nunique()),
            "by_stratum": {
                g: {
                    "clips": int(len(gdf)),
                    "speakers": int(gdf["speaker_id"].nunique()),
                    "conversations": int(gdf["conv_id"].nunique()),
                }
                for g, gdf in df.groupby("stratum")
            },
            "by_raw_accent": {
                a: {
                    "clips": int(len(adf)),
                    "speakers": int(adf["speaker_id"].nunique()),
                    "conversations": int(adf["conv_id"].nunique()),
                }
                for a, adf in df.groupby("accent")
            },
        }

    inventory = {
        "source": ed_cfg["repo_id"],
        "profile": profile_name,
        "hf_total_rows": int(len(raw_ed)),
        "hf_val_test_speaker_overlap": int(len(val_spks & tst_spks)),
        "hf_val_test_conv_overlap": int(len(val_convs & tst_convs)),
        "excluded_exposed_edacc_speakers": sorted(exposed["exposed_edacc_speakers"]),
        "excluded_exposed_edacc_conversations": sorted(exposed["exposed_edacc_convs"]),
        "eligible_pool_total": _part_summary(elig),
        "eligible_pool_profile": _part_summary(elig_profile),
        "canary_sentinel": _part_summary(sent_df),
        "test_heldout": _part_summary(test_df),
    }

    sent_df.to_csv(sent_csv, index=False)
    test_df.to_csv(test_csv, index=False)
    with open(inv_json, "w", encoding="utf-8") as f:
        json.dump(inventory, f, indent=2)

    return sent_df, test_df, inventory


def build_unlabelled_stream_manifest(
    cfg: dict[str, Any],
    profile_name: str,
    run_dir: Path,
    stream_seed: int = 42,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build unexposed unlabelled Common Voice 27 adaptation stream (K windows).

    Uses local unexposed Common Voice 27 files when present, or falls back to
    DTU54DL/common-accent audio (discarding transcripts) on Colab/Kaggle.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    stream_csv = run_dir / f"stream_manifest_seed{stream_seed}.csv"
    meta_json = run_dir / f"stream_metadata_seed{stream_seed}.json"

    if use_cache and stream_csv.exists() and meta_json.exists():
        df = pd.read_csv(stream_csv)
        with open(meta_json, "r", encoding="utf-8") as f:
            meta = json.load(f)
        st_cfg = cfg["data"]["stream"]
        if bool(st_cfg.get("require_exact_cv27", True)) and str(meta.get("source", "")).startswith("hf_fallback"):
            raise RuntimeError(
                "Cached stream manifest used non-equivalent Hugging Face fallback while "
                "require_exact_cv27=True. Delete stale stream cache or mount exact CV27 audio."
            )
        return df, meta

    prof = cfg["profiles"][profile_name]
    st_cfg = cfg["data"]["stream"]
    n_windows = int(prof["n_windows"])
    clips_per_window = int(prof["clips_per_window"])
    n_stream = n_windows * clips_per_window
    min_dur = float(st_cfg["min_duration_s"])
    max_dur = float(st_cfg["max_duration_s"])
    min_rms = float(st_cfg["min_rms"])

    exposed = load_exposed_registry(cfg)
    exposed_clips = exposed["exposed_stream_clips"]
    cv27_dir = resolve_cv27_dir(cfg)
    require_exact_cv27 = bool(st_cfg.get("require_exact_cv27", True))
    allow_hf_fallback = bool(st_cfg.get("allow_hf_fallback", False))

    rows: list[dict[str, Any]] = []
    excluded_reasons: dict[str, int] = {}
    rng = np.random.default_rng(stream_seed)

    if cv27_dir is not None and cv27_dir.exists():
        # Sort purely by filename so clip ordering is identical across Windows and Linux/Colab/Kaggle.
        all_files = sorted(cv27_dir.glob("*.mp3"), key=lambda p: p.name)
        unexposed_files = [p for p in all_files if p.stem not in exposed_clips]
        perm = rng.permutation(len(unexposed_files))
        source_desc = "local_cv27_cohort3_unexposed"
        parity_status = "exact_cv27_unexposed"
        metadata_note = (
            "Exact unexposed Common Voice 27 cohort3 audio pool resolved; strictly excluded all "
            f"{len(exposed_clips)} exposed stream clip_ids from artifacts/manifest_2000.csv."
        )
        for idx in perm:
            if len(rows) >= n_stream:
                break
            fpath = unexposed_files[int(idx)]
            cid = fpath.stem
            try:
                wav = load_cached_waveform(cid, fpath)
                dur_s = float(len(wav) / TARGET_SR)
                if not np.isfinite(wav).all():
                    excluded_reasons["non_finite"] = excluded_reasons.get("non_finite", 0) + 1
                    continue
                if dur_s < min_dur or dur_s > max_dur:
                    excluded_reasons["duration_out_of_range"] = excluded_reasons.get("duration_out_of_range", 0) + 1
                    continue
                rms = float(np.sqrt(np.mean(wav ** 2)))
                if rms < min_rms:
                    excluded_reasons["near_silent"] = excluded_reasons.get("near_silent", 0) + 1
                    continue
                npy_path = AUDIO_CACHE_DIR / f"{cid}.npy"
                rows.append({
                    "clip_id": cid,
                    "filepath": str(npy_path),
                    "duration_s": round(dur_s, 4),
                    "rms": round(rms, 6),
                    "stratum": "Stream_Unlabelled",
                    "corpus_src": "common_voice_27",
                    "split": "stream",
                    "window": -1,
                })
            except Exception:
                excluded_reasons["decode_error"] = excluded_reasons.get("decode_error", 0) + 1
        total_pool = len(unexposed_files)
    elif not require_exact_cv27 and allow_hf_fallback:
        from huggingface_hub import hf_hub_download

        hf_repo = st_cfg.get("hf_fallback_repo", "DTU54DL/common-accent")
        pq_path = hf_hub_download(
            repo_id=hf_repo,
            filename="data/train-00000-of-00001-fc6c4977ae9f62c1.parquet",
            repo_type="dataset",
        )
        raw_tbl = pq.read_table(pq_path, columns=["audio"]).to_pandas()
        perm = rng.permutation(len(raw_tbl))
        source_desc = f"hf_fallback_{hf_repo}_audio_only"
        parity_status = "non_equivalent_hf_fallback"
        metadata_note = (
            f"NON-EQUIVALENT OPT-IN FALLBACK: Loaded audio-only stream from {hf_repo} "
            "(not Common Voice 27 cohort3; do not claim corpus parity with cpu_pilot_v1)."
        )
        AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        for idx in perm:
            if len(rows) >= n_stream:
                break
            cid = f"cv_accent_train_{int(idx):05d}"
            try:
                wav, _, dur_s = decode_audio_bytes(raw_tbl.iloc[int(idx)]["audio"]["bytes"], TARGET_SR)
                if not np.isfinite(wav).all() or dur_s < min_dur or dur_s > max_dur:
                    continue
                rms = float(np.sqrt(np.mean(wav ** 2)))
                if rms < min_rms:
                    continue
                npy_path = AUDIO_CACHE_DIR / f"{cid}.npy"
                np.save(str(npy_path), wav.astype(np.float32))
                rows.append({
                    "clip_id": cid,
                    "filepath": str(npy_path),
                    "duration_s": round(dur_s, 4),
                    "rms": round(rms, 6),
                    "stratum": "Stream_Unlabelled",
                    "corpus_src": hf_repo,
                    "split": "stream",
                    "window": -1,
                })
            except Exception:
                excluded_reasons["decode_error"] = excluded_reasons.get("decode_error", 0) + 1
        total_pool = len(raw_tbl)
    else:
        raise FileNotFoundError(
            "Exact unexposed Common Voice 27 audio pool not found, and silent Hugging Face fallback "
            "is disabled (data.stream.require_exact_cv27=true) to preserve strict CPU/GPU dataset parity. "
            f"Expected local directory '{PROJECT_ROOT / st_cfg['local_cv27_dir']}' or mounted Colab/Kaggle path "
            "via env var UA_DSG_CV27_DIR / UA_DSG_AUDIO_ROOT (e.g. Google Drive '/content/drive/MyDrive/dsg_ctta_audio_only' "
            "or Kaggle dataset '/kaggle/input/dsg-ctta-audio-only')."
        )

    stream_df = pd.DataFrame(rows).iloc[:n_stream].reset_index(drop=True)
    if len(stream_df) < n_stream:
        raise RuntimeError(f"Expected {n_stream} stream clips, got {len(stream_df)}")

    stream_df["window"] = np.repeat(np.arange(1, n_windows + 1), clips_per_window)

    stream_df = stream_df.sort_values(["window", "clip_id"]).reset_index(drop=True)
    stream_df.to_csv(stream_csv, index=False)

    meta = {
        "source": source_desc,
        "parity_status": parity_status,
        "stream_seed": int(stream_seed),
        "available_unexposed_pool": int(total_pool),
        "selected_stream_clips": int(len(stream_df)),
        "excluded_exposed_clip_count": int(len(exposed_clips)),
        "n_windows": n_windows,
        "clips_per_window": clips_per_window,
        "excluded_during_scan": excluded_reasons,
        "metadata_limitation": metadata_note,
    }
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return stream_df, meta


def build_acoustic_stress_stream(cfg: dict[str, Any], max_clips_per_phase: int | None = None) -> pd.DataFrame:
    """Build separate unlabelled acoustic stress stream (L2-ARCTIC clean -> corrupted -> recovery)."""
    stress_cfg = cfg["data"]["acoustic_stress"]
    audio_root = resolve_audio_root(cfg)
    primary_dir = (audio_root / "primary" / "audio") if (audio_root and (audio_root / "primary" / "audio").exists()) else (PROJECT_ROOT / stress_cfg["primary_dir"])
    corrupted_dir = (audio_root / "corrupted") if (audio_root and (audio_root / "corrupted").exists()) else (PROJECT_ROOT / stress_cfg["corrupted_dir"])
    if not primary_dir.exists() or not corrupted_dir.exists():
        return pd.DataFrame()

    primary_files = sorted(primary_dir.glob("*.wav"))
    primary_speakers = sorted({f.name.split("_")[0] for f in primary_files})
    half = len(primary_speakers) // 2
    w1_spks = set(primary_speakers[:half])
    w6_spks = set(primary_speakers[half:])

    rows: list[dict[str, Any]] = []
    phases = [
        (1, "W1_L2_Clean", [f for f in primary_files if f.name.split("_")[0] in w1_spks], "l2_arctic_clean"),
        (2, "W2_Noise_Moderate", sorted((corrupted_dir / "noise_moderate").glob("*.wav")), "corrupted_noise_moderate"),
        (3, "W3_Babble_Moderate", sorted((corrupted_dir / "babble_moderate").glob("*.wav")), "corrupted_babble_moderate"),
        (4, "W4_Reverberation", sorted((corrupted_dir / "reverberation").glob("*.wav")), "corrupted_reverberation"),
        (5, "W5_Noise_Severe", sorted((corrupted_dir / "noise_severe").glob("*.wav")), "corrupted_noise_severe"),
        (6, "W6_L2_Recovery", [f for f in primary_files if f.name.split("_")[0] in w6_spks], "l2_arctic_clean"),
    ]
    for w_idx, phase_name, files, corpus_tag in phases:
        if max_clips_per_phase is not None:
            files = files[:max_clips_per_phase]
        for f in files:
            cid = f"stress_w{w_idx}_{f.stem}"
            wav = load_cached_waveform(cid, f)
            dur = float(len(wav) / TARGET_SR)
            rows.append({
                "clip_id": cid,
                "filepath": str(AUDIO_CACHE_DIR / f"{cid}.npy"),
                "duration_s": round(dur, 4),
                "stratum": phase_name,
                "corpus_src": corpus_tag,
                "split": "stress_stream",
                "window": w_idx,
            })
    return pd.DataFrame(rows)


def load_westbrook_supplementary_df(
    cfg: dict[str, Any],
    max_per_corpus: int = 250,
    seed: int = 42,
) -> pd.DataFrame:
    """Load strictly unexposed westbrook/English_Accent_DataSet clips, preserving corpus_src."""
    from huggingface_hub import hf_hub_download

    exposed = load_exposed_registry(cfg)
    exp_spks = exposed["exposed_all_speakers"]
    repo_id = cfg["data"]["supplementary"]["westbrook_repo"]

    rows: list[dict[str, Any]] = []
    for rf in ["data/validation-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"]:
        pq_path = hf_hub_download(repo_id=repo_id, filename=rf, repo_type="dataset")
        schema_meta = pq.read_schema(pq_path).metadata
        hf_meta = json.loads(schema_meta[b"huggingface"].decode("utf-8"))
        acc_names = hf_meta["info"]["features"]["accent"]["names"]
        df = pd.read_parquet(pq_path)
        df["accent_name"] = df["accent"].map(lambda i: acc_names[int(i)])
        df["corpus_src"] = df["audio_id"].astype(str).str.split("_").str[0]
        df["speaker_id"] = df["speaker_id"].astype(str)
        df["real_ref"] = df["raw_text"].fillna("").astype(str).map(normalize_text)
        df = df[
            (~df["speaker_id"].isin(exp_spks))
            & (df["duration"] >= 1.2)
            & (df["duration"] <= 10.0)
            & (df["real_ref"].str.split().str.len() >= 3)
        ]
        for _, r in df.iterrows():
            cid = f"wb_{r['audio_id']}"
            safe_id = re.sub(r'[<>:"/\\|?*]', "_", cid)
            npy_path = AUDIO_CACHE_DIR / f"{safe_id}.npy"
            if not npy_path.exists():
                AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                wav, _, dur = decode_audio_bytes(r["audio"]["bytes"], TARGET_SR)
                np.save(str(npy_path), wav.astype(np.float32))
            else:
                dur = float(r["duration"])
            rows.append({
                "clip_id": cid,
                "filepath": str(npy_path),
                "speaker_id": str(r["speaker_id"]),
                "stratum": str(r["corpus_src"]),
                "accent": str(r["accent_name"]),
                "corpus_src": str(r["corpus_src"]),
                "duration_s": round(float(dur), 4),
                "real_ref": str(r["real_ref"]),
                "split": "supp_westbrook",
                "window": 0,
            })

    out_df = pd.DataFrame(rows).drop_duplicates(subset=["clip_id"]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    parts = []
    for c, cdf in out_df.groupby("corpus_src"):
        if len(cdf) > max_per_corpus:
            picked = rng.choice(cdf.index.to_numpy(), size=max_per_corpus, replace=False)
            parts.append(cdf.loc[picked])
        else:
            parts.append(cdf)
    return pd.concat(parts, ignore_index=True).sort_values("clip_id").reset_index(drop=True)


def load_dialects_supplementary_df(
    cfg: dict[str, Any],
    configs_subset: list[str] | None = None,
    max_per_config: int = 80,
    seed: int = 42,
) -> pd.DataFrame:
    """Load optional ylacombe/english_dialects British Isles read-speech evaluation (kept separate from EDACC)."""
    from datasets import Audio, load_dataset

    repo_id = cfg["data"]["supplementary"]["dialects_repo"]
    if configs_subset is None:
        configs_subset = ["irish_male", "scottish_male", "scottish_female", "northern_female", "southern_female"]

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for sub_cfg in configs_subset:
        ds = load_dataset(repo_id, sub_cfg, split="train").cast_column("audio", Audio(decode=False))
        idxs = np.arange(len(ds))
        if len(idxs) > max_per_config:
            idxs = rng.choice(idxs, size=max_per_config, replace=False)
        for idx in idxs:
            item = ds[int(idx)]
            aud = item["audio"]
            raw_bytes = aud.get("bytes") if isinstance(aud, dict) else None
            if raw_bytes is not None:
                arr, _, dur = decode_audio_bytes(raw_bytes, TARGET_SR)
            elif isinstance(aud, dict) and aud.get("path"):
                arr, _, dur = load_and_resample_audio(aud["path"], target_sr=TARGET_SR)
            else:
                arr = np.asarray(aud["array"], dtype=np.float32)
                sr = int(aud["sampling_rate"])
                if arr.ndim > 1:
                    arr = arr.mean(axis=1)
                if sr != TARGET_SR and len(arr) > 0:
                    arr = resample_poly(arr, TARGET_SR, sr).astype(np.float32)
                dur = float(len(arr) / TARGET_SR)
            ref = normalize_text(item["text"])
            if dur < 1.2 or dur > 12.0 or len(ref.split()) < 3:
                continue
            cid = f"engdial_{sub_cfg}_{item['line_id']}"
            safe_id = re.sub(r'[<>:"/\\|?*]', "_", cid)
            npy_path = AUDIO_CACHE_DIR / f"{safe_id}.npy"
            if not npy_path.exists():
                np.save(str(npy_path), arr.astype(np.float32))
            rows.append({
                "clip_id": cid,
                "filepath": str(npy_path),
                "speaker_id": f"edial_{sub_cfg}_{item['speaker_id']}",
                "stratum": sub_cfg,
                "accent": sub_cfg,
                "corpus_src": "english_dialects",
                "duration_s": round(dur, 4),
                "real_ref": ref,
                "split": "supp_dialects",
                "window": 0,
            })
    return pd.DataFrame(rows).sort_values("clip_id").reset_index(drop=True)


def verify_partition_disjointness(
    sentinel_df: pd.DataFrame,
    test_df: pd.DataFrame,
    stream_df: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed validation of speaker, conversation, clip, and label isolation."""
    exposed = load_exposed_registry(cfg)

    s_clips = set(sentinel_df["clip_id"].astype(str))
    t_clips = set(test_df["clip_id"].astype(str))
    st_clips = set(stream_df["clip_id"].astype(str))

    s_spks = set(sentinel_df["speaker_id"].astype(str))
    t_spks = set(test_df["speaker_id"].astype(str))
    s_convs = set(sentinel_df["conv_id"].astype(str))
    t_convs = set(test_df["conv_id"].astype(str))

    checks = {
        "sentinel_vs_test_clip_overlap": len(s_clips & t_clips),
        "sentinel_vs_test_speaker_overlap": len(s_spks & t_spks),
        "sentinel_vs_test_conv_overlap": len(s_convs & t_convs),
        "sentinel_vs_exposed_speaker_overlap": len(s_spks & exposed["exposed_edacc_speakers"]),
        "test_vs_exposed_speaker_overlap": len(t_spks & exposed["exposed_edacc_speakers"]),
        "sentinel_vs_exposed_conv_overlap": len(s_convs & exposed["exposed_edacc_convs"]),
        "test_vs_exposed_conv_overlap": len(t_convs & exposed["exposed_edacc_convs"]),
        "stream_vs_exposed_clip_overlap": len(st_clips & exposed["exposed_stream_clips"]),
        "stream_has_ref_column": int(any(c in stream_df.columns for c in ("real_ref", "ref", "text", "silver_ref"))),
        "sentinel_empty_refs": int((sentinel_df["real_ref"].fillna("").str.strip() == "").sum()),
        "test_empty_refs": int((test_df["real_ref"].fillna("").str.strip() == "").sum()),
        "sentinel_missing_conv_id": int((sentinel_df["conv_id"].isna() | (sentinel_df["conv_id"].astype(str).str.strip() == "")).sum()),
        "test_missing_conv_id": int((test_df["conv_id"].isna() | (test_df["conv_id"].astype(str).str.strip() == "")).sum()),
        "sentinel_missing_speaker_id": int((sentinel_df["speaker_id"].isna() | (sentinel_df["speaker_id"].astype(str).str.strip() == "")).sum()),
        "test_missing_speaker_id": int((test_df["speaker_id"].isna() | (test_df["speaker_id"].astype(str).str.strip() == "")).sum()),
    }
    bad = {k: v for k, v in checks.items() if v != 0}
    if bad:
        raise AssertionError(f"Partition disjointness / validity check failed: {bad}")
    return checks
