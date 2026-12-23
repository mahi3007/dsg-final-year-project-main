"""Deterministic 2,000-clip curation, audio validation, and Sentinel/Stream partitioning."""

from __future__ import annotations

import glob
import hashlib
import io
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

from .metrics import normalize_text
from .models import DEFAULT_ASR_MODEL, get_default_device, load_wav2vec2_asr


PROJECT_ROOT = Path(__file__).resolve().parents[2]
AUDIO_ROOT = PROJECT_ROOT / "dsg_ctta_audio_only" / "audio" / "stage6m" / "cohort3_reconciled_assets"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
TARGET_SR = 16000
REAL_ACCENT_REPO = "westbrook/English_Accent_DataSet"
REAL_ACCENT_PARQUET = "data/test-00000-of-00001.parquet"
REAL_SENTINEL_STRATA = ["American", "English", "Irish", "Scottish", "L2_NonNative"]


def resolve_audio_path(path: str | Path) -> Path:
    """Resolve an audio path across local workspace directories."""
    p = Path(path)
    if p.exists():
        return p
    for base in (AUDIO_ROOT, ARTIFACTS_DIR / "sentinel_audio"):
        candidate = base / p.name
        if candidate.exists():
            return candidate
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


def load_and_resample_audio(path: str | Path, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int, float]:
    """Decode audio file, convert to mono float32, resample to 16 kHz, return (audio, orig_sr, duration_s)."""
    resolved = resolve_audio_path(path)
    data, orig_sr = sf.read(str(resolved), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    dur_s = float(len(data) / orig_sr)
    if orig_sr != target_sr and len(data) > 0:
        data = resample_poly(data, target_sr, orig_sr).astype(np.float32)
    return data, int(orig_sr), dur_s


def _kmeans_l2(x: np.ndarray, k: int = 5, n_iter: int = 30, seed: int = 42) -> np.ndarray:
    """Deterministic L2-normalized K-Means in pure NumPy."""
    rng = np.random.default_rng(seed)
    norms = np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-8)
    xn = x / norms
    # k-means++ style deterministic init
    n = xn.shape[0]
    centroids = np.zeros((k, xn.shape[1]), dtype=np.float64)
    centroids[0] = xn[rng.integers(0, n)]
    for c in range(1, k):
        dists = np.min([np.sum((xn - centroids[j]) ** 2, axis=1) for j in range(c)], axis=0)
        probs = dists / dists.sum()
        centroids[c] = xn[rng.choice(n, p=probs)]

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(n_iter):
        # (n, k) squared distances
        dmat = np.sum((xn[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dmat, axis=1)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        for j in range(k):
            pts = xn[labels == j]
            if len(pts) > 0:
                c_vec = pts.mean(axis=0)
                centroids[j] = c_vec / max(1e-8, np.linalg.norm(c_vec))
    return labels


def _download_real_accent_parquet() -> Path:
    """Locate or download the real-accent dataset parquet file via HuggingFace Hub."""
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(
            repo_id=REAL_ACCENT_REPO,
            filename=REAL_ACCENT_PARQUET,
            repo_type="dataset",
            local_files_only=True,
        )
        return Path(path)
    except Exception:
        path = hf_hub_download(
            repo_id=REAL_ACCENT_REPO,
            filename=REAL_ACCENT_PARQUET,
            repo_type="dataset",
            local_files_only=False,
        )
        return Path(path)


def _map_real_accent_stratum(accent_name: str) -> str | None:
    """Map dataset accent labels into 5 clean accent strata."""
    if accent_name in {"American", "English", "Irish", "Scottish"}:
        return accent_name
    if accent_name in {"NorthernIrish", "Canadian"}:
        return None
    return "L2_NonNative"


def prepare_real_sentinel_panel(
    artifacts_dir: Path = ARTIFACTS_DIR,
    n_per_stratum: int = 80,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Curate a balanced 400-clip Sentinel Panel with real audio, real transcripts, and real accent labels."""
    parquet_path = _download_real_accent_parquet()
    schema_meta = pq.read_schema(parquet_path).metadata
    hf_meta = json.loads(schema_meta[b"huggingface"].decode("utf-8"))
    accent_names = hf_meta["info"]["features"]["accent"]["names"]

    raw_df = pd.read_parquet(parquet_path)
    raw_df["accent_name"] = raw_df["accent"].map(lambda i: accent_names[int(i)])
    raw_df["corpus_src"] = raw_df["audio_id"].astype(str).str.split("_").str[0]
    raw_df["norm_text"] = raw_df["raw_text"].fillna("").astype(str).map(normalize_text)
    raw_df["stratum"] = raw_df["accent_name"].map(_map_real_accent_stratum)

    valid_df = raw_df[
        (raw_df["duration"] >= 1.2)
        & (raw_df["duration"] <= 10.0)
        & (raw_df["norm_text"].str.split().str.len() >= 2)
        & (raw_df["stratum"].notna())
    ].reset_index(drop=True)

    rng = np.random.default_rng(seed)
    chosen_parts: list[pd.DataFrame] = []
    for g in REAL_SENTINEL_STRATA:
        gdf = valid_df[valid_df["stratum"] == g]
        if len(gdf) < n_per_stratum:
            raise RuntimeError(f"Stratum {g} has only {len(gdf)} valid clips, need {n_per_stratum}")
        picked = rng.choice(gdf.index.to_numpy(), size=n_per_stratum, replace=False)
        chosen_parts.append(valid_df.loc[picked])

    chosen_df = pd.concat(chosen_parts, ignore_index=True)
    sentinel_audio_dir = artifacts_dir / "sentinel_audio"
    sentinel_audio_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    ref_rows: list[dict[str, Any]] = []

    for _, row in chosen_df.iterrows():
        cid = str(row["audio_id"])
        data, orig_sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        dur_s = float(len(data) / orig_sr)
        if orig_sr != TARGET_SR and len(data) > 0:
            data = resample_poly(data, TARGET_SR, orig_sr).astype(np.float32)
        rms = float(np.sqrt(np.mean(data ** 2)))

        safe_cid = re.sub(r'[<>:"/\\|?*]', "_", cid)
        wav_path = sentinel_audio_dir / f"{safe_cid}.wav"
        sf.write(str(wav_path), data, TARGET_SR, subtype="PCM_16")

        manifest_rows.append({
            "clip_id": cid,
            "filepath": str(wav_path),
            "orig_sr": int(orig_sr),
            "duration_s": round(dur_s, 4),
            "rms": round(rms, 6),
            "file_size_bytes": wav_path.stat().st_size,
            "sha256": sha256_file(wav_path),
            "stratum": str(row["stratum"]),
            "split": "sentinel",
            "window": 0,
        })
        ref_rows.append({
            "clip_id": cid,
            "stratum": str(row["stratum"]),
            "accent": str(row["accent_name"]),
            "speaker_id": str(row["speaker_id"]),
            "corpus_src": str(row["corpus_src"]),
            "duration_s": round(dur_s, 4),
            "real_ref": str(row["norm_text"]),
        })

    sent_manifest_df = pd.DataFrame(manifest_rows)
    ref_df = pd.DataFrame(ref_rows).sort_values("clip_id").reset_index(drop=True)
    ref_df.to_csv(artifacts_dir / "sentinel_refs.csv", index=False)
    return sent_manifest_df, ref_df


def prepare_2000_clip_manifest(
    audio_root: Path = AUDIO_ROOT,
    artifacts_dir: Path = ARTIFACTS_DIR,
    n_clips: int = 2000,
    n_sentinel: int = 400,
    n_windows: int = 4,
    seed: int = 42,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Curate 400 real-accent Sentinel clips and 1,600 unlabelled Stream clips (K=4 windows)."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = artifacts_dir / "manifest_2000.csv"
    summary_path = artifacts_dir / "data_summary.json"
    refs_path = artifacts_dir / "sentinel_refs.csv"

    if use_cache and manifest_path.exists() and refs_path.exists():
        cached_df = pd.read_csv(manifest_path)
        if set(REAL_SENTINEL_STRATA).issubset(set(cached_df[cached_df["split"] == "sentinel"]["stratum"].unique())):
            cached_df["filepath"] = cached_df["filepath"].map(lambda p: str(resolve_audio_path(p)))
            return cached_df

    n_per_stratum = n_sentinel // len(REAL_SENTINEL_STRATA)
    sent_df, ref_df = prepare_real_sentinel_panel(artifacts_dir=artifacts_dir, n_per_stratum=n_per_stratum, seed=seed)

    n_stream = n_clips - len(sent_df)
    all_files = sorted(glob.glob(str(audio_root / "*.mp3")))
    if len(all_files) < n_stream:
        raise RuntimeError(f"Found only {len(all_files)} mp3 files, need {n_stream}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(all_files))

    stream_rows: list[dict[str, Any]] = []
    excluded_reasons: dict[str, int] = {}

    for idx in perm:
        if len(stream_rows) >= n_stream:
            break
        fpath = Path(all_files[idx])
        try:
            audio, orig_sr, dur_s = load_and_resample_audio(fpath, TARGET_SR)
            if not np.isfinite(audio).all():
                excluded_reasons["non_finite"] = excluded_reasons.get("non_finite", 0) + 1
                continue
            if dur_s < 1.2 or dur_s > 10.0:
                excluded_reasons["duration_out_of_range"] = excluded_reasons.get("duration_out_of_range", 0) + 1
                continue
            rms = float(np.sqrt(np.mean(audio ** 2)))
            if rms < 1e-4:
                excluded_reasons["near_silent"] = excluded_reasons.get("near_silent", 0) + 1
                continue
            stream_rows.append({
                "clip_id": fpath.stem,
                "filepath": str(fpath),
                "orig_sr": orig_sr,
                "duration_s": round(dur_s, 4),
                "rms": round(rms, 6),
                "file_size_bytes": fpath.stat().st_size,
                "sha256": sha256_file(fpath),
                "stratum": "Stream_Unlabelled",
                "split": "stream",
                "window": -1,
            })
        except Exception:
            excluded_reasons["decode_error"] = excluded_reasons.get("decode_error", 0) + 1

    stream_df = pd.DataFrame(stream_rows)
    if len(stream_df) != n_stream:
        raise RuntimeError(f"Expected {n_stream} valid stream clips, got {len(stream_df)}")

    stream_perm = rng.permutation(len(stream_df))
    window_size = len(stream_perm) // n_windows
    for w in range(n_windows):
        start_w = w * window_size
        end_w = (w + 1) * window_size if w < n_windows - 1 else len(stream_perm)
        stream_df.loc[stream_perm[start_w:end_w], "window"] = w + 1

    df = pd.concat([sent_df, stream_df], ignore_index=True)
    df = df.sort_values(["split", "window", "clip_id"]).reset_index(drop=True)
    df.to_csv(manifest_path, index=False)

    summary = {
        "sentinel_corpus": f"{REAL_ACCENT_REPO} (test split: real transcripts & self-reported accent labels)",
        "stream_corpus": "Common Voice 27.0 (dsg_ctta_audio_only/cohort3_reconciled_assets, unlabelled)",
        "total_available_stream_mp3": len(all_files),
        "selected_clips": len(df),
        "sentinel_clips": int((df["split"] == "sentinel").sum()),
        "stream_clips": int((df["split"] == "stream").sum()),
        "windows": n_windows,
        "stratum_counts_sentinel": df[df["split"] == "sentinel"]["stratum"].value_counts().sort_index().to_dict(),
        "accent_breakdown_sentinel": ref_df["accent"].value_counts().to_dict(),
        "excluded_during_stream_scan": excluded_reasons,
        "seed": seed,
        "note": "Sentinel Panel uses real ground-truth human transcripts and real self-reported accent strata (American, English, Irish, Scottish, L2_NonNative) from westbrook/English_Accent_DataSet, completely speaker- and corpus-disjoint from the 1,600-clip Common Voice 27 adaptation stream.",
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return df
