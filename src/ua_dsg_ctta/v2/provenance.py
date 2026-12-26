"""Immutable HF checkpoint and dataset revision provenance loaders for v2_research (fail-closed)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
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
    load_cached_waveform,
    load_exposed_registry,
    map_edacc_accent_stratum,
)
from ..metrics import normalize_text
from ..models import get_default_device

_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_MUTABLE_REFS = frozenset({"", "main", "master", "latest", "head", "none", "null"})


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

    parts = [_fetch_shard(rf) for rf in shards]
    ed = pd.concat(parts, ignore_index=True)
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
    use_cache: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build disjoint Canary & Held-Out EDACC partitions from the pinned dataset revision."""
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
        if inv.get("revision") == rev:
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
        AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        min_dur, max_dur = float(ed_cfg["min_duration_s"]), float(ed_cfg["max_duration_s"])
        rows_out: list[dict[str, Any]] = []
        missing: dict[str, list[pd.Series]] = {}
        for _, row in selected_df.iterrows():
            safe_id = re.sub(r'[<>:"/\\|?*]', "_", str(row["clip_id"]))
            npy_path = AUDIO_CACHE_DIR / f"{safe_id}.npy"
            if npy_path.exists():
                arr = np.load(str(npy_path))
                dur = float(len(arr) / TARGET_SR)
                if min_dur <= dur <= max_dur:
                    rec = row.to_dict()
                    rec["filepath"] = str(npy_path)
                    rec["duration_s"] = round(dur, 4)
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
                        wav, _, dur = decode_audio_bytes(audio_col[pos]["bytes"], target_sr=TARGET_SR)
                        if not np.isfinite(wav).all() or dur < min_dur or dur > max_dur:
                            continue
                        safe_id = re.sub(r'[<>:"/\\|?*]', "_", str(r["clip_id"]))
                        npy_path = AUDIO_CACHE_DIR / f"{safe_id}.npy"
                        np.save(str(npy_path), wav.astype(np.float32))
                        rec = r.to_dict()
                        rec["filepath"] = str(npy_path)
                        rec["duration_s"] = round(dur, 4)
                        rows_out.append(rec)
        return pd.DataFrame(rows_out).sort_values("clip_id").reset_index(drop=True)

    sent_cand = _sample_balanced_by_speaker(elig[elig["partition"] == "canary_sentinel"].copy(), int(prof["sentinel_max_clips"] * 1.5), seed)
    test_cand = _sample_balanced_by_speaker(elig[elig["partition"] == "test_heldout"].copy(), int(prof["test_max_clips"] * 1.5), seed + 1)
    sent_df = _sample_balanced_by_speaker(_materialize_pinned(sent_cand), int(prof["sentinel_max_clips"]), seed)
    test_df = _sample_balanced_by_speaker(_materialize_pinned(test_cand), int(prof["test_max_clips"]), seed + 1)
    sent_df["split"], sent_df["window"] = "canary_sentinel", 0
    test_df["split"], test_df["window"] = "test_heldout", 0

    cols = ["clip_id", "filepath", "speaker_id", "conv_id", "accent", "l1", "stratum", "corpus_src", "hf_split", "duration_s", "real_ref", "split", "window"]
    sent_df = sent_df[cols].sort_values("clip_id").reset_index(drop=True)
    test_df = test_df[cols].sort_values("clip_id").reset_index(drop=True)

    inv = {
        "source": repo_id,
        "revision": rev,
        "splits": ["validation", "test"],
        "canary_clips": int(len(sent_df)),
        "canary_conversations": int(sent_df["conv_id"].nunique()),
        "canary_speakers": int(sent_df["speaker_id"].nunique()),
        "heldout_clips": int(len(test_df)),
        "heldout_conversations": int(test_df["conv_id"].nunique()),
        "heldout_speakers": int(test_df["speaker_id"].nunique()),
    }
    sent_df.to_csv(sent_csv, index=False)
    test_df.to_csv(test_csv, index=False)
    with open(inv_json, "w", encoding="utf-8") as f:
        json.dump(inv, f, indent=2)
    return sent_df, test_df, inv


def load_westbrook_v2_df(cfg: dict[str, Any], max_per_corpus: int = 250, seed: int = 42) -> pd.DataFrame:
    """Load strictly unexposed Westbrook segments pinned to an immutable HF dataset revision."""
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
            safe_id = re.sub(r'[<>:"/\\|?*]', "_", cid)
            npy_path = AUDIO_CACHE_DIR / f"{safe_id}.npy"
            if not npy_path.exists():
                AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                wav, _, dur = decode_audio_bytes(r["audio"]["bytes"], TARGET_SR)
                np.save(str(npy_path), wav.astype(np.float32))
            else:
                dur = float(r["duration"])
            rows.append({
                "clip_id": cid, "filepath": str(npy_path), "speaker_id": str(r["speaker_id"]),
                "stratum": str(r["corpus_src"]), "accent": str(r["accent_name"]), "corpus_src": str(r["corpus_src"]),
                "duration_s": round(float(dur), 4), "real_ref": str(r["real_ref"]), "split": "supp_westbrook", "window": 0,
            })
    out_df = pd.DataFrame(rows).drop_duplicates(subset=["clip_id"]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    parts = [
        cdf.loc[rng.choice(cdf.index.to_numpy(), size=max_per_corpus, replace=False)] if len(cdf) > max_per_corpus else cdf
        for _, cdf in out_df.groupby("corpus_src")
    ]
    return pd.concat(parts, ignore_index=True).sort_values("clip_id").reset_index(drop=True)


def load_dialects_v2_df(
    cfg: dict[str, Any],
    configs_subset: list[str] | None = None,
    max_per_config: int = 80,
    seed: int = 42,
) -> pd.DataFrame:
    """Load English Dialects split pinned strictly to an immutable HF dataset revision."""
    from datasets import Audio, load_dataset

    ext_cfg = cfg["data"]["external"]
    repo_id = str(ext_cfg["dialects_repo"])
    rev = validate_immutable_revision(ext_cfg.get("dialects_revision"), label=f"dialects ({repo_id})")
    if configs_subset is None:
        configs_subset = ["irish_male", "scottish_male", "scottish_female", "northern_female", "southern_female"]

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for sub_cfg in configs_subset:
        ds = load_dataset(repo_id, sub_cfg, split="train", revision=rev).cast_column("audio", Audio(decode=False))
        idxs = np.arange(len(ds))
        if len(idxs) > max_per_config:
            idxs = rng.choice(idxs, size=max_per_config, replace=False)
        for idx in idxs:
            item = ds[int(idx)]
            aud = item["audio"]
            raw_b = aud.get("bytes") if isinstance(aud, dict) else None
            if raw_b is not None:
                arr, _, dur = decode_audio_bytes(raw_b, TARGET_SR)
            else:
                arr = np.asarray(aud["array"], dtype=np.float32)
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
                "clip_id": cid, "filepath": str(npy_path), "speaker_id": f"edial_{sub_cfg}_{item['speaker_id']}",
                "stratum": sub_cfg, "accent": sub_cfg, "corpus_src": "english_dialects",
                "duration_s": round(dur, 4), "real_ref": ref, "split": "supp_dialects", "window": 0,
            })
    return pd.DataFrame(rows).sort_values("clip_id").reset_index(drop=True)
