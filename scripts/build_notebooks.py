"""Generate Google Colab / Kaggle & local CPU compatible notebooks for UA-DSG-CTTA."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]

COLAB_KAGGLE_SETUP = """
import os, sys, subprocess, torch
from pathlib import Path

# Auto-detect Google Colab / Kaggle / Local environment
IN_COLAB = "google.colab" in sys.modules or Path("/content").exists()
IN_KAGGLE = Path("/kaggle/working").exists()

if (IN_COLAB or IN_KAGGLE) and not Path("src/ua_dsg_ctta").exists():
    # Adjust repo URL if running standalone on Colab/Kaggle
    repo_url = os.environ.get("UA_DSG_REPO_URL", "https://github.com/mahi3007/dsg-final-year-project-main.git")
    target = Path("dsg-final-year-project-main")
    if not target.exists():
        subprocess.run(["git", "clone", repo_url, str(target)], check=True)
    os.chdir(target)

if IN_COLAB or IN_KAGGLE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "jiwer", "reportlab", "pyyaml", "soundfile", "scipy", "huggingface_hub", "datasets"], check=True)
    if IN_COLAB and not Path("/content/drive/MyDrive").exists():
        try:
            from google.colab import drive  # type: ignore
            drive.mount("/content/drive")
        except Exception as e:
            print(f"Drive mount skipped: {e}")

sys.path.insert(0, os.path.abspath("src"))
from ua_dsg_ctta.data import load_experiment_config, resolve_cv27_dir

_cv27_resolved = resolve_cv27_dir(load_experiment_config())
PROFILE = "full_gpu" if torch.cuda.is_available() else "cpu_pilot"
print(f"Environment: {'Colab' if IN_COLAB else ('Kaggle' if IN_KAGGLE else 'Local')} | CUDA={torch.cuda.is_available()} | Active profile={PROFILE}")
if _cv27_resolved is None:
    print("[ACTION NEEDED for full_gpu] Exact CV27 pool (dsg_ctta_audio_only) not found yet. Set os.environ['UA_DSG_CV27_DIR'] or mount Drive / Kaggle dataset.")
else:
    print(f"[PARITY OK] Exact unexposed CV27 directory resolved -> {_cv27_resolved}")
""".strip()


def _md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip())


def _code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip())


def _save_nb(cells: list[nbf.NotebookNode], path: Path) -> None:
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.11"}
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)


def build_nb1() -> None:
    cells = [
        _md("""
# 01 — Conversation-Disjoint EDACC Inventory & Static Baseline (`wav2vec2-base-960h`)
Runs on **Google Colab / Kaggle (`full_gpu`)** and **Local CPU (`cpu_pilot`)** using the exact same split logic and preprocessing.
- Excludes all previously exposed EDACC conversations & speakers from `artifacts/sentinel_refs.csv`.
- Splits EDACC at the **dyadic conversation level** (`Canary Sentinel` vs. `Unseen Held-Out Test`).
- Requires the exact unexposed Common Voice 27 pool (`cohort3_reconciled_assets`, with exposed `manifest_2000.csv` clips excluded) for strict CPU/GPU dataset parity.
"""),
        _code(COLAB_KAGGLE_SETUP),
        _code("""
import json, pandas as pd
from ua_dsg_ctta.data import (
    RESULTS_DIR,
    build_edacc_partitions,
    build_unlabelled_stream_manifest,
    load_experiment_config,
    verify_partition_disjointness,
)
from ua_dsg_ctta.runner import run_static_arm

cfg = load_experiment_config()
prof = cfg["profiles"][PROFILE]
run_dir = RESULTS_DIR / prof["run_id"]
seed_dir = run_dir / f"seed_{prof['stream_seeds'][0]}"
seed_dir.mkdir(parents=True, exist_ok=True)

sentinel_df, test_df, edacc_inv = build_edacc_partitions(cfg, PROFILE, run_dir, use_cache=True)
stream_df, stream_meta = build_unlabelled_stream_manifest(cfg, PROFILE, run_dir, stream_seed=int(prof["stream_seeds"][0]), use_cache=True)
checks = verify_partition_disjointness(sentinel_df, test_df, stream_df, cfg)
print("Disjointness checks (all must be 0):", checks)
print("Canary Sentinel:", edacc_inv["canary_sentinel"]["by_stratum"])
print("Unseen Held-Out Test:", edacc_inv["test_heldout"]["by_stratum"])
"""),
        _code("""
wf_cache = {}
static_sum, static_sent, static_test, static_stream = run_static_arm(
    cfg["model"]["model_id"], sentinel_df, test_df, stream_df,
    int(prof["eval_batch_size"]), int(cfg["model"]["blank_id"]), seed_dir, wf_cache,
)
print("Static Unseen Held-Out Test Metrics:")
print(json.dumps(static_sum["test_metrics"], indent=2))
"""),
    ]
    _save_nb(cells, ROOT / "01_static_baseline.ipynb")


def build_nb2() -> None:
    cells = [
        _md("""
# 02 — Continual SUTA Baseline & UA-SUTA Ablation (Without DSG Gate)
Compares:
1. **Ungated SUTA** (standard LayerNorm entropy+MCC adaptation without blank-frame exclusion or static anchor)
2. **UA-SUTA (No Gate)** (confident blank-frame exclusion + immutable Static-KL + Static L2 anchor + joint single optimizer step)
"""),
        _code(COLAB_KAGGLE_SETUP),
        _code("""
import json, pandas as pd
from ua_dsg_ctta.data import RESULTS_DIR, build_edacc_partitions, build_unlabelled_stream_manifest, load_experiment_config
from ua_dsg_ctta.runner import _suta_cfg_from_dict, run_adaptive_arm

cfg = load_experiment_config()
prof = cfg["profiles"][PROFILE]
run_dir = RESULTS_DIR / prof["run_id"]
seed_dir = run_dir / f"seed_{prof['stream_seeds'][0]}"

sentinel_df, test_df, _ = build_edacc_partitions(cfg, PROFILE, run_dir, use_cache=True)
stream_df, _ = build_unlabelled_stream_manifest(cfg, PROFILE, run_dir, stream_seed=int(prof["stream_seeds"][0]), use_cache=True)
static_sent = pd.read_csv(seed_dir / "static_sentinel.csv")
static_test = pd.read_csv(seed_dir / "static_test.csv")
wf_cache = {}

ungated_sum, _, _ = run_adaptive_arm(
    "ungated_suta", "Ungated SUTA", cfg["model"]["model_id"], _suta_cfg_from_dict(cfg["suta_baseline"]),
    None, False, sentinel_df, test_df, stream_df, static_sent, static_test,
    int(prof["eval_batch_size"]), int(prof["adapt_batch_size"]), bool(prof.get("eval_test_every_window", False)),
    seed_dir, wf_cache,
)
uasuta_sum, _, _ = run_adaptive_arm(
    "ua_suta_nogate", "UA-SUTA (No Gate)", cfg["model"]["model_id"], _suta_cfg_from_dict(cfg["ua_suta"]),
    None, False, sentinel_df, test_df, stream_df, static_sent, static_test,
    int(prof["eval_batch_size"]), int(prof["adapt_batch_size"]), bool(prof.get("eval_test_every_window", False)),
    seed_dir, wf_cache,
)
print("Ungated SUTA Final Held-Out Test:", json.dumps(ungated_sum["final_test"], indent=2))
print("UA-SUTA (No Gate) Final Held-Out Test:", json.dumps(uasuta_sum["final_test"], indent=2))
"""),
    ]
    _save_nb(cells, ROOT / "02_suta_ctta.ipynb")


def build_nb3() -> None:
    cells = [
        _md("""
# 03 — Full UA-DSG-CTTA (Conversation-Clustered DSG + Transactional Rollback)
Evaluates **UA-DSG-CTTA** using:
- Paired **conversation-cluster** stratified bootstrap on Canary Sentinel ($M = 2 + 2K + 1$ multiplicity-adjusted UCB, keeping both dyadic speakers and their utterances together) + secondary **speaker-cluster** sensitivity tracking
- Independent protection for overall WER, worst-group WER, best-group WER, per-stratum WER (vs. Static & Live), and disparity
- Exact rollback of LayerNorm weights + AdamW optimizer state and rollback-triggered LR backoff
"""),
        _code(COLAB_KAGGLE_SETUP),
        _code("""
import json, pandas as pd
from ua_dsg_ctta.data import RESULTS_DIR, build_edacc_partitions, build_unlabelled_stream_manifest, load_experiment_config
from ua_dsg_ctta.runner import _dsg_cfg_from_dict, _suta_cfg_from_dict, run_adaptive_arm

cfg = load_experiment_config()
prof = cfg["profiles"][PROFILE]
run_dir = RESULTS_DIR / prof["run_id"]
seed_dir = run_dir / f"seed_{prof['stream_seeds'][0]}"

sentinel_df, test_df, _ = build_edacc_partitions(cfg, PROFILE, run_dir, use_cache=True)
stream_df, _ = build_unlabelled_stream_manifest(cfg, PROFILE, run_dir, stream_seed=int(prof["stream_seeds"][0]), use_cache=True)
static_sent = pd.read_csv(seed_dir / "static_sentinel.csv")
static_test = pd.read_csv(seed_dir / "static_test.csv")
wf_cache = {}

uadsg_sum, _, _ = run_adaptive_arm(
    "ua_dsg_ctta", "UA-DSG-CTTA (Full)", cfg["model"]["model_id"], _suta_cfg_from_dict(cfg["ua_suta"]),
    _dsg_cfg_from_dict(cfg["dsg"], int(prof["n_bootstrap"])), True,
    sentinel_df, test_df, stream_df, static_sent, static_test,
    int(prof["eval_batch_size"]), int(prof["adapt_batch_size"]), bool(prof.get("eval_test_every_window", False)),
    seed_dir, wf_cache,
)
print("UA-DSG-CTTA Final Held-Out Test:", json.dumps(uadsg_sum["final_test"], indent=2))
for wlog in uadsg_sum["windows"]:
    print(f"W{wlog['window']}: {wlog['decision']} | reasons={wlog['gate_evaluation']['rejection_reasons']}")
"""),
    ]
    _save_nb(cells, ROOT / "03_our_approach_ua_dsg_ctta.ipynb")


def build_nb4() -> None:
    cells = [
        _md("""
# 04 — Full 4-Arm Benchmark, Acoustic Stress Experiment & PDF Report
Runs (or loads cached) full suite for `PROFILE` (`full_gpu` on Colab/Kaggle GPU, `cpu_pilot` on CPU), computes primary **conversation-clustered** 95% CIs (+ secondary **speaker-clustered** sensitivity CIs) across EDACC accent strata on the Unseen Held-Out Test Set, plots comparisons, and compiles the PDF report under `results/<run_id>/`.
"""),
        _code(COLAB_KAGGLE_SETUP),
        _code("""
import json
from ua_dsg_ctta.data import RESULTS_DIR, load_experiment_config
from ua_dsg_ctta.pdf_report import generate_run_results_pdf, plot_suite_figures
from ua_dsg_ctta.runner import run_profile_suite

cfg = load_experiment_config()
run_dir = RESULTS_DIR / cfg["profiles"][PROFILE]["run_id"]
suite = run_profile_suite(profile_name=PROFILE, use_cache=True)
plot_suite_figures(suite, run_dir)
pdf_path = generate_run_results_pdf(run_dir)
print("Saved PDF report:", pdf_path)
print("Held-Out Contrasts (Primary Conversation-Clustered):", json.dumps(suite["seed_results"][0]["heldout_test_contrasts"], indent=2))
if suite.get("multi_seed_aggregate"):
    print("Multi-Seed Paired Aggregate:", json.dumps(suite["multi_seed_aggregate"]["paired_contrasts_conversation"], indent=2))
"""),
    ]
    _save_nb(cells, ROOT / "04_comparison_and_pdf_report.ipynb")


if __name__ == "__main__":
    build_nb1()
    build_nb2()
    build_nb3()
    build_nb4()
    print("Built all 4 Colab/Kaggle + CPU notebooks successfully.")
