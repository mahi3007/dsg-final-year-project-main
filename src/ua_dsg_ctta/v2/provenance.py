"""Immutable HF checkpoint and dataset revision provenance loaders with verified audio caching for v2_research."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
import soundfile as sf
from scipy.signal import resample_poly
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from ..data import (
    AUDIO_CACHE_DIR,
    PROJECT_ROOT,
    TARGET_SR,
    _HttpRangeFile,
    _sample_balanced_by_speaker,
    assign_conversations_to_partitions,
    clean_edacc_reference,
    decode_audio_bytes,
    load_exposed_registry,
    map_edacc_accent_stratum,
    resolve_audio_root,
    resolve_cv27_dir,
    sha256_file,
)
from ..metrics import normalize_text
from ..models import get_default_device
from .external import build_apptek_connected_components, load_official_apptek_word_mappings

_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_MUTABLE_REFS = frozenset({"", "main", "master", "latest", "head", "none", "null"})
V2_AUDIO_CACHE_DIR = PROJECT_ROOT / "cache_audio" / "v2"


def _safe_clip_id(clip_id: str) -> str:
    return re.sub(r'[<>:"/\\|?*]', "_", str(clip_id))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_audio_collection_sha256(records: list[tuple[str, str, str]]) -> str:
    """Compute canonical SHA-256 over sorted (clip_id, source_or_rev_id, npy_sha256) tuples."""
    h = hashlib.sha256()
    for cid, src_id, npy_sha in sorted(records):
        h.update(f"{cid}|{src_id}|{npy_sha}\n".encode("utf-8"))
    return h.hexdigest()


def validate_immutable_revision(revision: Any, *, label: str) -> str:
    """Validate that a HuggingFace model/dataset revision is an immutable 40-char lowercase commit SHA."""
    if not isinstance(revision, str):
        raise ValueError(f"Immutable 40-char commit SHA required for {label}; got {revision!r} (never fall back to main/latest).")
    rev = revision.strip()
    if rev.lower() in _MUTABLE_REFS or not _COMMIT_SHA_RE.match(rev):
        raise ValueError(
            f"Mutable or invalid revision {revision!r} for {label}. Require an immutable 40-char hex commit SHA."
        )
    return rev


def validate_v2_provenance_config(cfg: dict[str, Any]) -> dict[str, str]:
    """Fail-closed check enforcing immutable commit SHAs across v2 model and all HF dataset sources."""
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})
    edacc_cfg = data_cfg.get("edacc", {})
    ext_cfg = data_cfg.get("external", {})
    return {
        f"model:{model_cfg.get('model_id', 'unknown')}": validate_immutable_revision(
            model_cfg.get("revision"), label=f"model ({model_cfg.get('model_id')})"
        ),
        f"dataset:{edacc_cfg.get('repo_id', 'unknown')}": validate_immutable_revision(
            edacc_cfg.get("revision"), label=f"edacc ({edacc_cfg.get('repo_id')})"
        ),
        f"dataset:{ext_cfg.get('apptek_repo', 'unknown')}": validate_immutable_revision(
            ext_cfg.get("apptek_revision"), label=f"apptek ({ext_cfg.get('apptek_repo')})"
        ),
        f"dataset:{ext_cfg.get('westbrook_repo', 'unknown')}": validate_immutable_revision(
            ext_cfg.get("westbrook_revision"), label=f"westbrook ({ext_cfg.get('westbrook_repo')})"
        ),
        f"dataset:{ext_cfg.get('dialects_repo', 'unknown')}": validate_immutable_revision(
            ext_cfg.get("dialects_revision"), label=f"dialects ({ext_cfg.get('dialects_repo')})"
        ),
    }


def compute_model_weight_sha256(model: torch.nn.Module) -> str:
    """Compute canonical SHA-256 over sorted parameter/buffer tensors for checkpoint provenance."""
    h = hashlib.sha256()
    sd = model.state_dict()
    for name in sorted(sd.keys()):
        tensor = sd[name].detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(tensor.dtype).encode("utf-8"))
        h.update(str(tuple(tensor.shape)).encode("utf-8"))
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def resolve_local_hf_snapshot_for_revision(repo_id: str, revision: str, *, kind: str = "models") -> Path | None:
    """Return cached HF snapshot directory ONLY if the exact immutable revision snapshot exists locally."""
    rev = validate_immutable_revision(revision, label=repo_id)
    snap = Path.home() / ".cache" / "huggingface" / "hub" / f"{kind}--{repo_id.replace('/', '--')}" / "snapshots" / rev
    return snap if snap.is_dir() else None


def load_v2_wav2vec2_asr(
    model_id: str,
    revision: str,
    *,
    device: str | None = None,
    local_files_only: bool | None = None,
) -> tuple[Wav2Vec2ForCTC, Wav2Vec2Processor, dict[str, Any]]:
    """Load Wav2Vec2 model and processor passing an explicit immutable revision to both."""
    rev = validate_immutable_revision(revision, label=model_id)
    dev = device if device is not None else get_default_device()
    local_snap = resolve_local_hf_snapshot_for_revision(model_id, rev, kind="models")

    if local_files_only is None:
        try:
            processor = Wav2Vec2Processor.from_pretrained(model_id, revision=rev, local_files_only=True)
            model = Wav2Vec2ForCTC.from_pretrained(model_id, revision=rev, local_files_only=True)
        except Exception:
            processor = Wav2Vec2Processor.from_pretrained(model_id, revision=rev, local_files_only=False)
            model = Wav2Vec2ForCTC.from_pretrained(model_id, revision=rev, local_files_only=False)
    else:
        processor = Wav2Vec2Processor.from_pretrained(model_id, revision=rev, local_files_only=local_files_only)
        model = Wav2Vec2ForCTC.from_pretrained(model_id, revision=rev, local_files_only=local_files_only)

    model.to(dev)
    model.eval()
    prov = {
        "model_id": model_id,
        "revision": rev,
        "local_snapshot_found": bool(local_snap is not None),
        "weight_sha256": compute_model_weight_sha256(model),
    }
    return model, processor, prov


def decode_v2_hf_audio_entry(audio_entry: Any, *, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int, float]:
    """Decode HF Audio(decode=False) supporting bytes, file path fallback, and failing closed if both absent."""
    if not isinstance(audio_entry, dict):
        raise ValueError(f"Expected dict from Audio(decode=False), got {type(audio_entry).__name__}")

    raw_bytes = audio_entry.get("bytes")
    if raw_bytes is not None:
        return decode_audio_bytes(raw_bytes, target_sr=target_sr)

    raw_path = audio_entry.get("path")
    if isinstance(raw_path, (str, Path)) and str(raw_path).strip():
        src_p = Path(raw_path)
        if not src_p.is_file():
            raise FileNotFoundError(f"HF Audio(decode=False) path does not exist: {src_p}")
        data, orig_sr = sf.read(str(src_p), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        dur_s = float(len(data) / max(1, orig_sr))
        if int(orig_sr) != int(target_sr) and len(data) > 0:
            data = resample_poly(data, int(target_sr), int(orig_sr)).astype(np.float32)
        return np.asarray(data, dtype=np.float32), int(orig_sr), dur_s

    raise ValueError("HF Audio(decode=False) record contains neither embedded 'bytes' nor a valid 'path'.")


def get_v2_revision_cache_path(
    dataset_slug: str,
    revision: str,
    clip_id: str,
    *,
    cache_root: Path = V2_AUDIO_CACHE_DIR,
) -> Path:
    """Return revision-scoped cache path: cache_root/{dataset}/{revision}/{clip_id}.npy."""
    rev = validate_immutable_revision(revision, label=dataset_slug)
    return cache_root / dataset_slug / rev / f"{_safe_clip_id(clip_id)}.npy"


def _read_verified_hf_cached_npy(
    npy_path: Path,
    *,
    dataset_slug: str,
    revision: str,
    clip_id: str,
) -> tuple[np.ndarray, str] | None:
    """Load cached .npy ONLY if its provenance sidecar matches dataset, revision, and npy bytes."""
    prov_path = npy_path.with_suffix(".prov.json")
    if not npy_path.is_file() or not prov_path.is_file():
        return None
    try:
        meta = json.loads(prov_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if (
        meta.get("source") != dataset_slug
        or meta.get("revision") != revision
        or meta.get("clip_id") != str(clip_id)
    ):
        return None
    actual_sha = sha256_file(npy_path)
    if meta.get("npy_sha256") != actual_sha:
        return None
    arr = np.load(str(npy_path)).astype(np.float32)
    return arr, actual_sha


def _write_verified_hf_cached_npy(
    npy_path: Path,
    waveform: np.ndarray,
    *,
    dataset_slug: str,
    revision: str,
    clip_id: str,
) -> str:
    npy_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(npy_path), np.asarray(waveform, dtype=np.float32))
    actual_sha = sha256_file(npy_path)
    prov_path = npy_path.with_suffix(".prov.json")
    prov_path.write_text(
        json.dumps(
            {
                "source": dataset_slug,
                "revision": revision,
                "clip_id": str(clip_id),
                "npy_sha256": actual_sha,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return actual_sha


def load_or_populate_hf_v2_waveform(
    *,
    dataset_slug: str,
    revision: str,
    clip_id: str,
    loader_fn: Callable[[], np.ndarray],
    cache_root: Path = V2_AUDIO_CACHE_DIR,
) -> tuple[np.ndarray, Path, str, str]:
    """Load revision-verified HF waveform from cache or compute, store, and write provenance sidecar."""
    rev = validate_immutable_revision(revision, label=dataset_slug)
    npy_path = get_v2_revision_cache_path(dataset_slug, rev, clip_id, cache_root=cache_root)
    hit = _read_verified_hf_cached_npy(npy_path, dataset_slug=dataset_slug, revision=rev, clip_id=str(clip_id))
    if hit is not None:
        arr, npy_sha = hit
        return arr, npy_path, npy_sha, "hit"
    status = "regenerated_mismatch" if (npy_path.exists() or npy_path.with_suffix(".prov.json").exists()) else "miss"
    arr = np.asarray(loader_fn(), dtype=np.float32)
    npy_sha = _write_verified_hf_cached_npy(npy_path, arr, dataset_slug=dataset_slug, revision=rev, clip_id=str(clip_id))
    return arr, npy_path, npy_sha, status


def load_v2_source_hashed_waveform(
    clip_id: str,
    src_path: str | Path,
    *,
    source_tag: str,
    cache_root: Path = V2_AUDIO_CACHE_DIR,
    target_sr: int = TARGET_SR,
) -> tuple[np.ndarray, Path, dict[str, Any]]:
    """Load local audio (CV27/stress) validating source file SHA-256 against cache provenance sidecar."""
    resolved = Path(src_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Local audio source missing for {source_tag}/{clip_id}: {resolved}")
    src_sha = sha256_file(resolved)
    safe_id = _safe_clip_id(clip_id)
    npy_path = cache_root / source_tag / f"{safe_id}.npy"
    prov_path = npy_path.with_suffix(".prov.json")

    cache_status = "miss"
    if npy_path.is_file() and prov_path.is_file():
        try:
            meta = json.loads(prov_path.read_text(encoding="utf-8"))
            if (
                meta.get("source_tag") == source_tag
                and meta.get("clip_id") == str(clip_id)
                and meta.get("source_sha256") == src_sha
                and meta.get("npy_sha256") == sha256_file(npy_path)
            ):
                arr = np.load(str(npy_path)).astype(np.float32)
                return arr, npy_path, {**meta, "cache_status": "hit"}
            cache_status = "regenerated_stale_source"
        except Exception:
            cache_status = "regenerated_corrupt_sidecar"
    elif npy_path.is_file():
        cache_status = "regenerated_unverified_legacy_npy"

    if resolved.suffix.lower() == ".npy":
        arr = np.load(str(resolved)).astype(np.float32)
    else:
        data, orig_sr = sf.read(str(resolved), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if int(orig_sr) != int(target_sr) and len(data) > 0:
            data = resample_poly(data, int(target_sr), int(orig_sr)).astype(np.float32)
        arr = np.asarray(data, dtype=np.float32)

    npy_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(npy_path), arr)
    npy_sha = sha256_file(npy_path)
    meta_out = {
        "source_tag": source_tag,
        "clip_id": str(clip_id),
        "source_path": str(resolved),
        "source_sha256": src_sha,
        "npy_sha256": npy_sha,
        "cache_status": cache_status,
    }
    prov_path.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    return arr, npy_path, meta_out


def fetch_edacc_v2_metadata_inventory(
    repo_id: str,
    revision: str,
    *,
    cache_path: Path | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch EDACC parquet metadata pinned strictly to an immutable dataset commit SHA."""
    from huggingface_hub import HfApi, hf_hub_url

    rev = validate_immutable_revision(revision, label=f"edacc ({repo_id})")
    if cache_path is None:
        cache_path = PROJECT_ROOT / "results" / f"v2_edacc_metadata_{rev[:12]}.parquet"
    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    api = HfApi()
    ds_info = api.dataset_info(repo_id, revision=rev)
    shards = sorted(s.rfilename for s in ds_info.siblings if s.rfilename.endswith(".parquet"))

    def _fetch_shard(rf: str) -> pd.DataFrame:
        sess = requests.Session()
        url = hf_hub_url(repo_id, rf, repo_type="dataset", revision=rev)
        h = sess.head(url, allow_redirects=True, timeout=20)
        pf = pq.ParquetFile(_HttpRangeFile(h.url, int(h.headers["Content-Length"]), sess))
        df = pf.read(columns=["speaker", "text", "accent", "raw_accent", "gender", "l1"]).to_pandas()
        df["hf_split"] = "validation" if "validation-" in rf else "test"
        df["shard"] = rf
        df["shard_row"] = np.arange(len(df), dtype=np.int64)
        return df

    ed = pd.concat([_fetch_shard(rf) for rf in shards], ignore_index=True)
    ed["speaker_id"] = ed["speaker"].astype(str)
    ed["conv_id"] = ed["speaker_id"].str.rsplit("-", n=1).str[0]
    ed["clip_id"] = (
        "edacc_"
        + ed["hf_split"]
        + "_"
        + ed["speaker_id"]
        + "_"
        + ed["shard"].str.extract(r"(\d+)-of-")[0]
        + "_"
        + ed["shard_row"].astype(str)
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ed.to_parquet(cache_path, index=False)
    return ed


def build_edacc_v2_partitions(
    cfg: dict[str, Any],
    profile_name: str,
    run_dir: Path,
    *,
    cache_root: Path = V2_AUDIO_CACHE_DIR,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build disjoint Canary & Held-Out EDACC partitions with revision-verified audio caches."""
    from huggingface_hub import hf_hub_download

    ed_cfg = cfg["data"]["edacc"]
    repo_id = str(ed_cfg["repo_id"])
    rev = validate_immutable_revision(ed_cfg.get("revision"), label=f"edacc ({repo_id})")
    run_dir.mkdir(parents=True, exist_ok=True)
    sent_csv = run_dir / f"edacc_canary_sentinel_{rev[:12]}.csv"
    test_csv = run_dir / f"edacc_test_heldout_{rev[:12]}.csv"
    inv_json = run_dir / "edacc_inventory.json"
    if use_cache and sent_csv.exists() and test_csv.exists() and inv_json.exists():
        sent_df = pd.read_csv(sent_csv)
        test_df = pd.read_csv(test_csv)
        with open(inv_json, "r", encoding="utf-8") as f:
            inv = json.load(f)
        if inv.get("revision") == rev and "canary_audio_content_sha256" in inv and "heldout_audio_content_sha256" in inv:
            return sent_df, test_df, inv

    prof = cfg["profiles"][profile_name]
    seed = int(cfg["data"]["seed"])
    exposed = load_exposed_registry(cfg)
    raw_ed = fetch_edacc_v2_metadata_inventory(repo_id=repo_id, revision=rev, use_cache=use_cache)

    elig = raw_ed[
        ~raw_ed["conv_id"].isin(exposed["exposed_edacc_convs"])
        & ~raw_ed["speaker_id"].isin(exposed["exposed_edacc_speakers"])
    ].copy()
    elig["real_ref"] = elig["text"].map(clean_edacc_reference)
    elig["word_count"] = elig["real_ref"].str.split().str.len()
    elig["stratum"] = elig["accent"].map(lambda a: map_edacc_accent_stratum(a, cfg))
    elig = elig[(elig["word_count"] >= int(ed_cfg["min_words"])) & (elig["stratum"].notna())].reset_index(drop=True)

    strata = sorted(elig["stratum"].unique().tolist())
    conv_to_part = assign_conversations_to_partitions(elig, strata=strata)
    elig["partition"] = elig["conv_id"].map(conv_to_part)
    elig["corpus_src"] = "edacc"

    def _materialize_pinned(selected_df: pd.DataFrame) -> pd.DataFrame:
        min_dur, max_dur = float(ed_cfg["min_duration_s"]), float(ed_cfg["max_duration_s"])
        rows_out: list[dict[str, Any]] = []
        missing: dict[str, list[pd.Series]] = {}
        for _, row in selected_df.iterrows():
            cid = str(row["clip_id"])
            npy_path = get_v2_revision_cache_path("edacc", rev, cid, cache_root=cache_root)
            hit = _read_verified_hf_cached_npy(npy_path, dataset_slug="edacc", revision=rev, clip_id=cid)
            if hit is not None:
                arr, npy_sha = hit
                dur = float(len(arr) / TARGET_SR)
                if min_dur <= dur <= max_dur:
                    rec = row.to_dict()
                    rec["filepath"] = str(npy_path)
                    rec["duration_s"] = round(dur, 4)
                    rec["npy_sha256"] = npy_sha
                    rows_out.append(rec)
            else:
                missing.setdefault(str(row["shard"]), []).append(row)

        for shard_name, shard_rows in sorted(missing.items()):
            local_pq = hf_hub_download(repo_id=repo_id, filename=shard_name, repo_type="dataset", revision=rev)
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
                        cid = str(r["clip_id"])
                        wav, _, dur = decode_audio_bytes(audio_col[pos]["bytes"], target_sr=TARGET_SR)
                        if not np.isfinite(wav).all() or dur < min_dur or dur > max_dur:
                            continue
                        npy_path = get_v2_revision_cache_path("edacc", rev, cid, cache_root=cache_root)
                        npy_sha = _write_verified_hf_cached_npy(
                            npy_path, wav, dataset_slug="edacc", revision=rev, clip_id=cid
                        )
                        rec = r.to_dict()
                        rec["filepath"] = str(npy_path)
                        rec["duration_s"] = round(dur, 4)
                        rec["npy_sha256"] = npy_sha
                        rows_out.append(rec)
        return pd.DataFrame(rows_out).sort_values("clip_id").reset_index(drop=True)

    sent_cand = _sample_balanced_by_speaker(elig[elig["partition"] == "canary_sentinel"].copy(), int(prof["sentinel_max_clips"] * 1.5), seed)
    test_cand = _sample_balanced_by_speaker(elig[elig["partition"] == "test_heldout"].copy(), int(prof["test_max_clips"] * 1.5), seed + 1)
    sent_df = _sample_balanced_by_speaker(_materialize_pinned(sent_cand), int(prof["sentinel_max_clips"]), seed)
    test_df = _sample_balanced_by_speaker(_materialize_pinned(test_cand), int(prof["test_max_clips"]), seed + 1)
    sent_df["split"], sent_df["window"] = "canary_sentinel", 0
    test_df["split"], test_df["window"] = "test_heldout", 0

    cols = ["clip_id", "filepath", "npy_sha256", "speaker_id", "conv_id", "accent", "l1", "stratum", "corpus_src", "hf_split", "duration_s", "real_ref", "split", "window"]
    sent_df = sent_df[cols].sort_values("clip_id").reset_index(drop=True)
    test_df = test_df[cols].sort_values("clip_id").reset_index(drop=True)

    can_sha = compute_audio_collection_sha256([(str(r["clip_id"]), rev, str(r["npy_sha256"])) for r in sent_df.to_dict("records")])
    ho_sha = compute_audio_collection_sha256([(str(r["clip_id"]), rev, str(r["npy_sha256"])) for r in test_df.to_dict("records")])
    inv = {
        "source": repo_id,
        "revision": rev,
        "splits": ["validation", "test"],
        "canary_clips": int(len(sent_df)),
        "canary_conversations": int(sent_df["conv_id"].nunique()),
        "canary_speakers": int(sent_df["speaker_id"].nunique()),
        "canary_audio_content_sha256": can_sha,
        "heldout_clips": int(len(test_df)),
        "heldout_conversations": int(test_df["conv_id"].nunique()),
        "heldout_speakers": int(test_df["speaker_id"].nunique()),
        "heldout_audio_content_sha256": ho_sha,
    }
    sent_df.to_csv(sent_csv, index=False)
    test_df.to_csv(test_csv, index=False)
    with open(inv_json, "w", encoding="utf-8") as f:
        json.dump(inv, f, indent=2)
    return sent_df, test_df, inv


def build_v2_unlabelled_stream_manifest(
    cfg: dict[str, Any],
    profile_name: str,
    run_dir: Path,
    *,
    stream_seed: int = 42,
    cache_root: Path = V2_AUDIO_CACHE_DIR,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build exact unexposed CV27 stream manifest with source-file SHA-256 verified caching."""
    run_dir.mkdir(parents=True, exist_ok=True)
    stream_csv = run_dir / f"stream_manifest_seed{stream_seed}.csv"
    meta_json = run_dir / f"stream_metadata_seed{stream_seed}.json"
    if use_cache and stream_csv.exists() and meta_json.exists():
        df = pd.read_csv(stream_csv)
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        if "source_sha256" in df.columns and "npy_sha256" in df.columns and "audio_content_sha256" in meta:
            return df, meta

    prof = cfg["profiles"][profile_name]
    st_cfg = cfg["data"]["stream"]
    n_windows = int(prof["n_windows"])
    clips_per_window = int(prof["clips_per_window"])
    n_stream = n_windows * clips_per_window
    min_dur, max_dur, min_rms = float(st_cfg["min_duration_s"]), float(st_cfg["max_duration_s"]), float(st_cfg["min_rms"])

    if not bool(st_cfg.get("require_exact_cv27", True)) or bool(st_cfg.get("allow_hf_fallback", False)):
        raise ValueError("v2 stream protocol requires require_exact_cv27=true and allow_hf_fallback=false.")
    cv27_dir = resolve_cv27_dir(cfg)
    if cv27_dir is None or not cv27_dir.exists():
        raise FileNotFoundError(
            "Exact unexposed Common Voice 27 audio directory not found while require_exact_cv27=true."
        )

    exposed_clips = load_exposed_registry(cfg)["exposed_stream_clips"]
    all_files = sorted(cv27_dir.glob("*.mp3"), key=lambda p: p.name)
    if not all_files:
        all_files = sorted(cv27_dir.glob("*.wav"), key=lambda p: p.name)
    unexposed_files = [p for p in all_files if p.stem not in exposed_clips]
    rng = np.random.default_rng(stream_seed)
    perm = rng.permutation(len(unexposed_files))

    rows: list[dict[str, Any]] = []
    for idx in perm:
        if len(rows) >= n_stream:
            break
        fpath = unexposed_files[int(idx)]
        cid = fpath.stem
        wav, npy_path, prov_meta = load_v2_source_hashed_waveform(
            cid, fpath, source_tag="cv27_stream", cache_root=cache_root, target_sr=TARGET_SR
        )
        dur_s = float(len(wav) / TARGET_SR)
        if not np.isfinite(wav).all() or dur_s < min_dur or dur_s > max_dur:
            continue
        rms = float(np.sqrt(np.mean(wav ** 2)))
        if rms < min_rms:
            continue
        rows.append({
            "clip_id": cid,
            "filepath": str(npy_path),
            "source_path": str(fpath),
            "source_sha256": str(prov_meta["source_sha256"]),
            "npy_sha256": str(prov_meta["npy_sha256"]),
            "duration_s": round(dur_s, 4),
            "rms": round(rms, 6),
            "stratum": "Stream_Unlabelled",
            "corpus_src": "common_voice_27",
            "split": "stream",
            "window": -1,
        })

    if len(rows) < n_stream:
        raise RuntimeError(f"Expected {n_stream} valid unexposed CV27 stream clips, got {len(rows)}.")

    stream_df = pd.DataFrame(rows).iloc[:n_stream].reset_index(drop=True)
    stream_df["window"] = np.repeat(np.arange(1, n_windows + 1), clips_per_window)
    stream_df = stream_df.sort_values(["window", "clip_id"]).reset_index(drop=True)
    stream_df.to_csv(stream_csv, index=False)

    content_sha = compute_audio_collection_sha256(
        [(str(r["clip_id"]), str(r["source_sha256"]), str(r["npy_sha256"])) for r in stream_df.to_dict("records")]
    )
    meta = {
        "source": "local_cv27_cohort3_unexposed",
        "parity_status": "exact_cv27_unexposed",
        "stream_seed": int(stream_seed),
        "available_unexposed_pool": int(len(unexposed_files)),
        "selected_stream_clips": int(len(stream_df)),
        "manifest_sha256": sha256_file(stream_csv),
        "audio_content_sha256": content_sha,
    }
    meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return stream_df, meta


def build_v2_acoustic_stress_stream(
    cfg: dict[str, Any],
    *,
    cache_root: Path = V2_AUDIO_CACHE_DIR,
    max_clips_per_phase: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build acoustic stress stream W1..W6 with source-file SHA-256 verified waveform caching."""
    stress_cfg = cfg["data"]["acoustic_stress"]
    audio_root = resolve_audio_root(cfg)
    primary_dir = (audio_root / "primary" / "audio") if (audio_root and (audio_root / "primary" / "audio").exists()) else (PROJECT_ROOT / stress_cfg["primary_dir"])
    corrupted_dir = (audio_root / "corrupted") if (audio_root and (audio_root / "corrupted").exists()) else (PROJECT_ROOT / stress_cfg["corrupted_dir"])
    if not primary_dir.exists() or not corrupted_dir.exists():
        raise FileNotFoundError("Acoustic stress stream assets not found under data.acoustic_stress paths.")

    primary_files = sorted(primary_dir.glob("*.wav"))
    primary_speakers = sorted({f.name.split("_")[0] for f in primary_files})
    half = len(primary_speakers) // 2
    w1_spks, w6_spks = set(primary_speakers[:half]), set(primary_speakers[half:])
    phases = [
        (1, "W1_L2_Clean", [f for f in primary_files if f.name.split("_")[0] in w1_spks], "l2_arctic_clean"),
        (2, "W2_Noise_Moderate", sorted((corrupted_dir / "noise_moderate").glob("*.wav")), "corrupted_noise_moderate"),
        (3, "W3_Babble_Moderate", sorted((corrupted_dir / "babble_moderate").glob("*.wav")), "corrupted_babble_moderate"),
        (4, "W4_Reverberation", sorted((corrupted_dir / "reverberation").glob("*.wav")), "corrupted_reverberation"),
        (5, "W5_Noise_Severe", sorted((corrupted_dir / "noise_severe").glob("*.wav")), "corrupted_noise_severe"),
        (6, "W6_L2_Recovery", [f for f in primary_files if f.name.split("_")[0] in w6_spks], "l2_arctic_clean"),
    ]
    rows: list[dict[str, Any]] = []
    for w_idx, phase_name, files, corpus_tag in phases:
        if max_clips_per_phase is not None:
            files = files[:max_clips_per_phase]
        for f in files:
            cid = f"stress_w{w_idx}_{f.stem}"
            wav, npy_path, prov_meta = load_v2_source_hashed_waveform(
                cid, f, source_tag="acoustic_stress", cache_root=cache_root, target_sr=TARGET_SR
            )
            rows.append({
                "clip_id": cid,
                "filepath": str(npy_path),
                "source_path": str(f),
                "source_sha256": str(prov_meta["source_sha256"]),
                "npy_sha256": str(prov_meta["npy_sha256"]),
                "duration_s": round(float(len(wav) / TARGET_SR), 4),
                "stratum": phase_name,
                "corpus_src": corpus_tag,
                "split": "stress_stream",
                "window": w_idx,
            })
    stress_df = pd.DataFrame(rows)
    if stress_df.empty:
        raise FileNotFoundError("Acoustic stress directory resolved, but zero stress .wav files were found.")
    content_sha = compute_audio_collection_sha256(
        [(str(r["clip_id"]), str(r["source_sha256"]), str(r["npy_sha256"])) for r in stress_df.to_dict("records")]
    )
    return stress_df, {"clips": int(len(stress_df)), "audio_content_sha256": content_sha}


def load_apptek_v2_df(
    cfg: dict[str, Any],
    *,
    cache_root: Path = V2_AUDIO_CACHE_DIR,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, str], dict[str, Any]]:
    """Load AppTek leaderboard_shortform pinned to an immutable HF commit SHA with revision-verified caching."""
    from datasets import Audio, load_dataset

    ext_cfg = cfg["data"]["external"]
    repo_id = str(ext_cfg["apptek_repo"])
    app_cfg = str(ext_cfg["apptek_config"])
    rev = validate_immutable_revision(ext_cfg.get("apptek_revision"), label=f"apptek ({repo_id})")
    word_map, word_map_sha256 = load_official_apptek_word_mappings(repo_id, revision=rev)

    ds_app = load_dataset(repo_id, app_cfg, revision=rev)
    split_name = "test" if "test" in ds_app else sorted(ds_app.keys())[0]
    ds_split = ds_app[split_name].cast_column("audio", Audio(decode=False))

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(ds_split):
        cid = str(item.get("segment_id", item.get("file_name", f"app_{idx:06d}")))
        aud = item["audio"]
        wav, npy_path, npy_sha, _ = load_or_populate_hf_v2_waveform(
            dataset_slug="apptek",
            revision=rev,
            clip_id=cid,
            loader_fn=lambda a=aud: decode_v2_hf_audio_entry(a, target_sr=TARGET_SR)[0],
            cache_root=cache_root,
        )
        rows.append({
            "clip_id": cid,
            "filepath": str(npy_path),
            "npy_sha256": npy_sha,
            "call_id": str(item.get("call_id", item.get("conversation_id", item.get("recording_id", f"call_{idx}")))),
            "speaker_id": str(item.get("speaker_id", item.get("speakers", ""))),
            "accent": str(item.get("accent", "")),
            "duration_s": round(float(len(wav) / TARGET_SR), 4),
            "ref": str(item.get("text", item.get("transcript", ""))),
        })

    apptek_df, comp_sum = build_apptek_connected_components(pd.DataFrame(rows))
    content_sha = compute_audio_collection_sha256(
        [(str(r["clip_id"]), rev, str(r["npy_sha256"])) for r in apptek_df.to_dict("records")]
    )
    meta = {
        "repo_id": repo_id,
        "revision": rev,
        "config": app_cfg,
        "split": split_name,
        "word_mappings_sha256": word_map_sha256,
        "clips": int(len(apptek_df)),
        "audio_content_sha256": content_sha,
    }
    return apptek_df, comp_sum, word_map, meta


def load_westbrook_v2_df(
    cfg: dict[str, Any],
    max_per_corpus: int = 250,
    seed: int = 42,
    *,
    cache_root: Path = V2_AUDIO_CACHE_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load strictly unexposed Westbrook segments pinned to an immutable HF dataset revision with verified caching."""
    from huggingface_hub import hf_hub_download

    ext_cfg = cfg["data"]["external"]
    repo_id = str(ext_cfg["westbrook_repo"])
    rev = validate_immutable_revision(ext_cfg.get("westbrook_revision"), label=f"westbrook ({repo_id})")
    exposed = load_exposed_registry(cfg)
    exp_spks = exposed["exposed_all_speakers"]

    rows: list[dict[str, Any]] = []
    for rf in ("data/validation-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"):
        pq_path = hf_hub_download(repo_id=repo_id, filename=rf, repo_type="dataset", revision=rev)
        schema_meta = pq.read_schema(pq_path).metadata
        acc_names = json.loads(schema_meta[b"huggingface"].decode("utf-8"))["info"]["features"]["accent"]["names"]
        df = pd.read_parquet(pq_path)
        df["accent_name"] = df["accent"].map(lambda i: acc_names[int(i)])
        df["corpus_src"] = df["audio_id"].astype(str).str.split("_").str[0]
        df["speaker_id"] = df["speaker_id"].astype(str)
        df["real_ref"] = df["raw_text"].fillna("").astype(str).map(normalize_text)
        df = df[(~df["speaker_id"].isin(exp_spks)) & (df["duration"] >= 1.2) & (df["duration"] <= 10.0) & (df["real_ref"].str.split().str.len() >= 3)]
        for _, r in df.iterrows():
            cid = f"wb_{r['audio_id']}"
            aud = r["audio"]
            wav, npy_path, npy_sha, _ = load_or_populate_hf_v2_waveform(
                dataset_slug="westbrook",
                revision=rev,
                clip_id=cid,
                loader_fn=lambda a=aud: decode_v2_hf_audio_entry(a, target_sr=TARGET_SR)[0],
                cache_root=cache_root,
            )
            rows.append({
                "clip_id": cid, "filepath": str(npy_path), "npy_sha256": npy_sha, "speaker_id": str(r["speaker_id"]),
                "stratum": str(r["corpus_src"]), "accent": str(r["accent_name"]), "corpus_src": str(r["corpus_src"]),
                "duration_s": round(float(len(wav) / TARGET_SR), 4), "real_ref": str(r["real_ref"]), "split": "supp_westbrook", "window": 0,
            })
    out_df = pd.DataFrame(rows).drop_duplicates(subset=["clip_id"]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    parts = [
        cdf.loc[rng.choice(cdf.index.to_numpy(), size=max_per_corpus, replace=False)] if len(cdf) > max_per_corpus else cdf
        for _, cdf in out_df.groupby("corpus_src")
    ]
    sel_df = pd.concat(parts, ignore_index=True).sort_values("clip_id").reset_index(drop=True)
    content_sha = compute_audio_collection_sha256(
        [(str(r["clip_id"]), rev, str(r["npy_sha256"])) for r in sel_df.to_dict("records")]
    )
    return sel_df, {
        "repo_id": repo_id, "revision": rev, "splits": ["validation", "test"],
        "clips": int(len(sel_df)), "audio_content_sha256": content_sha,
    }


def load_dialects_v2_df(
    cfg: dict[str, Any],
    configs_subset: list[str] | None = None,
    max_per_config: int = 80,
    seed: int = 42,
    *,
    cache_root: Path = V2_AUDIO_CACHE_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load English Dialects split pinned to immutable HF revision handling both path and bytes Audio(decode=False)."""
    from datasets import Audio, load_dataset

    ext_cfg = cfg["data"]["external"]
    repo_id = str(ext_cfg["dialects_repo"])
    rev = validate_immutable_revision(ext_cfg.get("dialects_revision"), label=f"dialects ({repo_id})")
    if configs_subset is None:
        configs_subset = ["irish_male", "scottish_male", "scottish_female", "northern_female", "southern_female"]

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for sub_cfg in configs_subset:
        ds = load_dataset(repo_id, sub_cfg, split="train", revision=rev).cast_column("audio", Audio(decode=False))
        idxs = np.arange(len(ds))
        if len(idxs) > max_per_config:
            idxs = rng.choice(idxs, size=max_per_config, replace=False)
        for idx in idxs:
            item = ds[int(idx)]
            aud = item["audio"]
            ref = normalize_text(item["text"])
            if len(ref.split()) < 3:
                continue
            cid = f"engdial_{sub_cfg}_{item['line_id']}"
            arr, npy_path, npy_sha, _ = load_or_populate_hf_v2_waveform(
                dataset_slug="english_dialects",
                revision=rev,
                clip_id=cid,
                loader_fn=lambda a=aud: decode_v2_hf_audio_entry(a, target_sr=TARGET_SR)[0],
                cache_root=cache_root,
            )
            dur = float(len(arr) / TARGET_SR)
            if dur < 1.2 or dur > 12.0:
                continue
            rows.append({
                "clip_id": cid, "filepath": str(npy_path), "npy_sha256": npy_sha,
                "speaker_id": f"edial_{sub_cfg}_{item['speaker_id']}",
                "stratum": sub_cfg, "accent": sub_cfg, "corpus_src": "english_dialects",
                "duration_s": round(dur, 4), "real_ref": ref, "split": "supp_dialects", "window": 0,
            })
    out_df = pd.DataFrame(rows).sort_values("clip_id").reset_index(drop=True)
    content_sha = compute_audio_collection_sha256(
        [(str(r["clip_id"]), rev, str(r["npy_sha256"])) for r in out_df.to_dict("records")]
    )
    return out_df, {
        "repo_id": repo_id, "revision": rev, "split": "train", "configs": list(configs_subset),
        "clips": int(len(out_df)), "audio_content_sha256": content_sha,
    }
