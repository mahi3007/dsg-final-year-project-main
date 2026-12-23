"""Generate the 4 Jupyter notebooks for the UA-DSG-CTTA Capstone Project."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]


def _md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip())


def _code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip())


def _save_nb(cells: list[nbf.NotebookNode], path: Path) -> None:
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.11"}
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)


def build_nb1() -> None:
    cells = [
        _md("""
# 01 — Static Baseline (`facebook/wav2vec2-base-960h`) & 2,000-Clip Curation
**Project:** Utility-Aware Disparity-Safe Continual Test-Time Adaptation for Accent-Robust ASR (UA-DSG-CTTA)  
**Institution:** S.R.K.R. Engineering College (Autonomous), Bhimavaram — Dept. of CSE (2023–2027)

### Objectives of this Notebook
1. Curate a **400-clip Real-Accent Sentinel Panel** from `westbrook/English_Accent_DataSet` (`American`, `English`, `Irish`, `Scottish`, `L2_NonNative`; 80 clips/accent) with **real human ground-truth transcripts** and **real self-reported accent labels**.
2. Deterministically curate a **1,600-clip unlabelled Adaptation Stream** ($K=4$ windows $\\times$ 400 clips) from `dsg_ctta_audio_only/cohort3_reconciled_assets` (100% speaker- and corpus-disjoint from the Sentinel Panel).
3. Load the verified real human reference transcripts for the 400 Sentinel clips (`artifacts/sentinel_refs.csv`).
4. Evaluate the **Static Baseline** (`facebook/wav2vec2-base-960h`, frozen) on GPU across all 2,000 clips.
"""),
        _code("""
import os, sys, json
sys.path.insert(0, os.path.abspath("src"))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from ua_dsg_ctta.data import prepare_2000_clip_manifest, ARTIFACTS_DIR
from ua_dsg_ctta.runner import load_sentinel_real_references, run_static_experiment

sns.set_theme(style="whitegrid")
"""),
        _code("""
manifest_df = prepare_2000_clip_manifest(use_cache=True)
print(f"Total curated clips: {len(manifest_df)}")
print(manifest_df["split"].value_counts())
display(manifest_df.head(5))
"""),
        _code("""
with open(ARTIFACTS_DIR / "data_summary.json", "r") as f:
    data_summary = json.load(f)
print("Data Summary:", json.dumps(data_summary, indent=2))

ct = pd.crosstab(manifest_df["stratum"], manifest_df["split"], margins=True)
display(ct)
"""),
        _code("""
ref_map = load_sentinel_real_references(manifest_df)
print(f"Loaded {len(ref_map)} real ground-truth Sentinel references.")

static_res = run_static_experiment(manifest_df, ref_map, use_cache=True)
print("Static Baseline Summary:")
print(json.dumps(static_res, indent=2))
"""),
        _code("""
static_sentinel = pd.read_csv(ARTIFACTS_DIR / "static_sentinel.csv")
static_stream = pd.read_csv(ARTIFACTS_DIR / "static_stream.csv")

m = static_res["sentinel_metrics"]
stratum_df = pd.DataFrame([
    {"Stratum": k, "Sentinel_WER (%)": v * 100.0}
    for k, v in sorted(m["stratum_wers"].items())
])
display(stratum_df)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.barplot(data=stratum_df, x="Stratum", y="Sentinel_WER (%)", ax=axes[0], palette="Blues_d", hue="Stratum", legend=False)
axes[0].axhline(m["overall_wer"] * 100, color="red", linestyle="--", label=f"Overall WER ({m['overall_wer']*100:.2f}%)")
axes[0].set_title(f"Static Baseline Per-Stratum WER (Disparity D = {m['disparity']*100:.2f}%)")
axes[0].legend()

sns.histplot(static_stream["mean_entropy"], bins=30, kde=True, ax=axes[1], color="#1B365D")
axes[1].set_title(f"Static Stream CTC Entropy (1,600 clips, mean={static_stream['mean_entropy'].mean():.4f})")
axes[1].set_xlabel("Mean Frame Entropy")
plt.tight_layout()
plt.show()
"""),
    ]
    _save_nb(cells, ROOT / "01_static_baseline.ipynb")


def build_nb2() -> None:
    cells = [
        _md("""
# 02 — Ungated SUTA (Single-Utterance / Mini-Batch Test-Time Adaptation)
**Project:** UA-DSG-CTTA | S.R.K.R. Engineering College (Autonomous)

### Methodology
- **Trainable Parameters:** Only **LayerNorm** weights and biases (`40,448 / 94,396,320` = 0.043% of `facebook/wav2vec2-base-960h`).
- **Adaptation Objective (SUTA):** Masked CTC **Entropy Minimization** + **Minimum Class Confusion (MCC)** over non-blank frames (`lr=5e-5`, `mcc_weight=0.3`, AdamW).
- **Continual Stream:** $K=4$ sequential windows (400 unlabelled clips/window, 1,600 clips total). Each window is transcribed *before* adaptation (prequential evaluation) and evaluated on the 400-clip Sentinel Panel after adaptation.
"""),
        _code("""
import os, sys, json
sys.path.insert(0, os.path.abspath("src"))

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from ua_dsg_ctta.data import prepare_2000_clip_manifest, ARTIFACTS_DIR
from ua_dsg_ctta.runner import load_sentinel_real_references, run_suta_experiment
from ua_dsg_ctta.suta import SutaConfig

sns.set_theme(style="whitegrid")
"""),
        _code("""
manifest_df = prepare_2000_clip_manifest(use_cache=True)
ref_map = load_sentinel_real_references(manifest_df)

suta_cfg = SutaConfig(lr=5e-5, mcc_weight=0.3, steps_per_batch=1)
suta_res = run_suta_experiment(manifest_df, ref_map, suta_cfg=suta_cfg, use_cache=True)
print(f"Ungated SUTA complete | Trainable params: {suta_res['trainable_params']:,}")
print("Final Sentinel Metrics:", json.dumps(suta_res["final_sentinel"], indent=2))
"""),
        _code("""
rows = []
for wlog in suta_res["windows"]:
    sm = wlog["sentinel_metrics"]
    rows.append({
        "Window": f"W{wlog['window']}",
        "Sentinel WER (%)": sm["overall_wer"] * 100,
        "Disparity D (%)": sm["disparity"] * 100,
        "Mean Entropy": sm["mean_entropy"],
        "Blank Ratio (%)": sm["mean_blank_ratio"] * 100,
        "Param Drift (L2)": wlog["param_drift_l2"],
    })
suta_df = pd.DataFrame(rows)
display(suta_df)
"""),
        _code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
axes[0].plot(suta_df["Window"], suta_df["Sentinel WER (%)"], marker="o", label="Sentinel WER (%)", color="#D97706")
axes[0].plot(suta_df["Window"], suta_df["Disparity D (%)"], marker="s", label="Disparity D (%)", color="#DC2626")
axes[0].set_title("Ungated SUTA: Sentinel WER & Disparity Across Windows")
axes[0].set_ylabel("Percentage (%)")
axes[0].legend()

axes[1].plot(suta_df["Window"], suta_df["Param Drift (L2)"], marker="^", color="#7C3AED")
axes[1].set_title("Ungated SUTA: LayerNorm Parameter Drift (L2)")
axes[1].set_ylabel("||theta_live - theta_static||_2")
plt.tight_layout()
plt.show()
"""),
    ]
    _save_nb(cells, ROOT / "02_suta_ctta.ipynb")


def build_nb3() -> None:
    cells = [
        _md("""
# 03 — Our Approach: UA-DSG-CTTA (Utility-Aware Disparity-Safe Continual TTA)
**Project:** UA-DSG-CTTA | S.R.K.R. Engineering College (Autonomous)

### Architecture & Statistical Safety Gate
1. **Three Model States & Confidence-Gated Live-Anchored Adaptation:** Immutable `Static` baseline (`wav2vec2-base-960h`), current `Live` model, and transactional `Shadow Candidate` produced by Early-Acoustic LayerNorm SUTA (`feature_projection` + `layers.0..5`, `frame_ent < 0.45`, `0.058 <= H <= 0.32`) with interleaved Live-KL preservation (`kl_weight=0.18`), L2 live anchor (`0.010`), and `1/w` LR decay.
2. **Disparity Safety Gate (DSG):** Evaluates all three models on the 400-clip Real-Accent Sentinel Panel using **paired stratified cluster-bootstrap** ($B=1000$, seed=42) with **$M=8$ multiplicity adjustment** ($\\alpha=0.05$, $\\alpha_{\\text{adj}}=0.00625$, **99.375% one-sided simultaneous UCB**):
   - **Event A:** Candidate utility vs. Static model.
   - **Event B:** Candidate utility vs. Live model.
   - **Event C (5 real accents):** Per-stratum regression guard across `American`, `English`, `Irish`, `L2_NonNative`, `Scottish`.
   - **Event D:** Cross-accent disparity non-increase ($\\Delta D = D_{\\text{cand}} - D_{\\text{live}}$).
3. **Transactional Commit / Rollback:** Candidate is committed **only if all 4 event families pass**; otherwise, both LayerNorm weights and AdamW optimizer state are rolled back exactly.
"""),
        _code("""
import os, sys, json
sys.path.insert(0, os.path.abspath("src"))

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from ua_dsg_ctta.data import prepare_2000_clip_manifest, ARTIFACTS_DIR
from ua_dsg_ctta.dsg import DsgConfig
from ua_dsg_ctta.runner import load_sentinel_real_references, run_ua_dsg_experiment
from ua_dsg_ctta.suta import SutaConfig

sns.set_theme(style="whitegrid")
"""),
        _code("""
manifest_df = prepare_2000_clip_manifest(use_cache=True)
ref_map = load_sentinel_real_references(manifest_df)

suta_cfg = SutaConfig(
    lr=4.5e-5,
    mcc_weight=0.45,
    steps_per_batch=1,
    anchor_weight=0.010,
    tau_low=0.058,
    tau_high=0.32,
    tau_kl=0.050,
    kl_weight=0.18,
    max_utt_blank_guard=0.94,
    max_frame_entropy=0.45,
    max_layernorm_layer=5,
    lr_decay_power=1.0,
)
dsg_cfg = DsgConfig(alpha=0.05, num_hypotheses=8, n_bootstrap=1000, seed=42)

dsg_res = run_ua_dsg_experiment(manifest_df, ref_map, suta_cfg=suta_cfg, dsg_cfg=dsg_cfg, use_cache=True)
print(f"UA-DSG-CTTA complete | Accepted: {dsg_res['accepted_windows']}/{dsg_res['total_windows']} ({dsg_res['acceptance_rate']*100:.1f}%)")
print("Final Live Sentinel Metrics:", json.dumps(dsg_res["final_sentinel"], indent=2))
"""),
        _code("""
gate_rows = []
for wlog in dsg_res["windows"]:
    g = wlog["gate_evaluation"]
    lm = wlog["live_sentinel_metrics"]
    gate_rows.append({
        "Window": f"W{wlog['window']}",
        "Decision": wlog["decision"],
        "Cand WER (%)": g["wer_cand"] * 100,
        "Live WER (%)": lm["overall_wer"] * 100,
        "Cand Disp (%)": g["disparity_cand"] * 100,
        "Live Disp (%)": lm["disparity"] * 100,
        "Event A": "PASS" if g["pass_event_a"] else "FAIL",
        "Event B": "PASS" if g["pass_event_b"] else "FAIL",
        "Event C": "PASS" if g["pass_event_c"] else "FAIL",
        "Event D": "PASS" if g["pass_event_d"] else "FAIL",
        "Drift L2": wlog["param_drift_l2"],
    })
gate_df = pd.DataFrame(gate_rows)
display(gate_df)
"""),
        _code("""
fig, ax = plt.subplots(figsize=(8.5, 4.2))
ax.plot(gate_df["Window"], gate_df["Cand WER (%)"], marker="o", linestyle="--", label="Shadow Candidate WER (%)", color="#94A3B8")
ax.plot(gate_df["Window"], gate_df["Live WER (%)"], marker="s", linewidth=2.2, label="Committed Live WER (%)", color="#059669")
for i, row in gate_df.iterrows():
    ax.annotate(row["Decision"].split()[0], (row["Window"], row["Live WER (%)"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, fontweight="bold")
ax.set_title("UA-DSG-CTTA: Shadow Candidate vs. Committed Live Sentinel WER")
ax.set_ylabel("Sentinel WER (%)")
ax.legend()
plt.tight_layout()
plt.show()
"""),
    ]
    _save_nb(cells, ROOT / "03_our_approach_ua_dsg_ctta.ipynb")


def build_nb4() -> None:
    cells = [
        _md("""
# 04 — Comparative Analysis & Final Results PDF Generation
**Project:** UA-DSG-CTTA | S.R.K.R. Engineering College (Autonomous)

This notebook consolidates results across all three experimental arms on the **2,000-clip** benchmark:
1. **Static Baseline** (`facebook/wav2vec2-base-960h`)
2. **Ungated SUTA (CTTA)**
3. **UA-DSG-CTTA (Our Approach)**

It generates publication-quality comparison figures and compiles the final results PDF (`reports/UA_DSG_CTTA_Final_Results_Report.pdf`).
"""),
        _code("""
import os, sys, json
sys.path.insert(0, os.path.abspath("src"))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from ua_dsg_ctta.data import ARTIFACTS_DIR
from ua_dsg_ctta.pdf_report import generate_final_results_pdf, REPORTS_DIR

sns.set_theme(style="whitegrid")
"""),
        _code("""
with open(ARTIFACTS_DIR / "static_summary.json", "r") as f:
    static_sum = json.load(f)
with open(ARTIFACTS_DIR / "suta_windows.json", "r") as f:
    suta_sum = json.load(f)
with open(ARTIFACTS_DIR / "ua_dsg_gate_log.json", "r") as f:
    dsg_sum = json.load(f)

st_m = static_sum["sentinel_metrics"]
su_m = suta_sum["final_sentinel"]
ds_m = dsg_sum["final_sentinel"]

comp_df = pd.DataFrame([
    {
        "Arm": "Static (Wav2Vec2-Base)",
        "Sentinel WER (%)": st_m["overall_wer"] * 100,
        "Disparity D (%)": st_m["disparity"] * 100,
        "Mean Entropy": st_m["mean_entropy"],
        "Blank Ratio (%)": st_m["mean_blank_ratio"] * 100,
        "Param Drift (L2)": 0.0,
        "Accepted Windows": "N/A",
    },
    {
        "Arm": "Ungated SUTA (CTTA)",
        "Sentinel WER (%)": su_m["overall_wer"] * 100,
        "Disparity D (%)": su_m["disparity"] * 100,
        "Mean Entropy": su_m["mean_entropy"],
        "Blank Ratio (%)": su_m["mean_blank_ratio"] * 100,
        "Param Drift (L2)": suta_sum["windows"][-1]["param_drift_l2"],
        "Accepted Windows": "4 / 4 (Ungated)",
    },
    {
        "Arm": "UA-DSG-CTTA (Ours)",
        "Sentinel WER (%)": ds_m["overall_wer"] * 100,
        "Disparity D (%)": ds_m["disparity"] * 100,
        "Mean Entropy": ds_m["mean_entropy"],
        "Blank Ratio (%)": ds_m["mean_blank_ratio"] * 100,
        "Param Drift (L2)": dsg_sum["windows"][-1]["param_drift_l2"],
        "Accepted Windows": f"{dsg_sum['accepted_windows']} / {dsg_sum['total_windows']}",
    },
])
display(comp_df)
"""),
        _code("""
# Per-stratum comparison table
strata = sorted(st_m["stratum_wers"].keys())
strat_rows = []
for g in strata:
    strat_rows.append({
        "Stratum": g,
        "Static WER (%)": st_m["stratum_wers"][g] * 100,
        "Ungated SUTA WER (%)": su_m["stratum_wers"][g] * 100,
        "UA-DSG-CTTA WER (%)": ds_m["stratum_wers"][g] * 100,
    })
strat_comp_df = pd.DataFrame(strat_rows)
display(strat_comp_df)

# Figure 1: Overall + Per-Stratum Bar Comparison
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
melted = strat_comp_df.melt(id_vars="Stratum", var_name="Arm", value_name="WER (%)")
sns.barplot(data=melted, x="Stratum", y="WER (%)", hue="Arm", ax=axes[0], palette=["#475569", "#D97706", "#059669"])
axes[0].set_title("Per-Stratum Sentinel WER Comparison")
axes[0].legend(fontsize=8)

x_arms = ["Static", "Ungated SUTA", "UA-DSG-CTTA (Ours)"]
wers = [st_m["overall_wer"]*100, su_m["overall_wer"]*100, ds_m["overall_wer"]*100]
disps = [st_m["disparity"]*100, su_m["disparity"]*100, ds_m["disparity"]*100]
x = np.arange(len(x_arms))
w = 0.35
axes[1].bar(x - w/2, wers, w, label="Overall WER (%)", color="#1B365D")
axes[1].bar(x + w/2, disps, w, label="Disparity D (%)", color="#DC2626")
axes[1].set_xticks(x)
axes[1].set_xticklabels(x_arms)
axes[1].set_title("Overall WER vs. Cross-Stratum Disparity (D)")
axes[1].legend()

plt.tight_layout()
fig.savefig(ARTIFACTS_DIR / "fig_comparison_overview.png", dpi=200, bbox_inches="tight")
plt.show()
"""),
        _code("""
# Figure 2: Window-by-Window Trajectories
win_labels = ["W0 (Init)"] + [f"W{w['window']}" for w in suta_sum["windows"]]
suta_wer_traj = [st_m["overall_wer"]*100] + [w["sentinel_metrics"]["overall_wer"]*100 for w in suta_sum["windows"]]
dsg_wer_traj = [st_m["overall_wer"]*100] + [w["live_sentinel_metrics"]["overall_wer"]*100 for w in dsg_sum["windows"]]
suta_disp_traj = [st_m["disparity"]*100] + [w["sentinel_metrics"]["disparity"]*100 for w in suta_sum["windows"]]
dsg_disp_traj = [st_m["disparity"]*100] + [w["live_sentinel_metrics"]["disparity"]*100 for w in dsg_sum["windows"]]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(win_labels, suta_wer_traj, marker="o", label="Ungated SUTA", color="#D97706", linewidth=2)
axes[0].plot(win_labels, dsg_wer_traj, marker="s", label="UA-DSG-CTTA (Ours)", color="#059669", linewidth=2.2)
axes[0].axhline(st_m["overall_wer"]*100, linestyle="--", color="#475569", label="Static Anchor")
axes[0].set_title("Overall Sentinel WER Trajectory Across Windows")
axes[0].set_ylabel("WER (%)")
axes[0].legend()

axes[1].plot(win_labels, suta_disp_traj, marker="o", label="Ungated SUTA", color="#D97706", linewidth=2)
axes[1].plot(win_labels, dsg_disp_traj, marker="s", label="UA-DSG-CTTA (Ours)", color="#059669", linewidth=2.2)
axes[1].axhline(st_m["disparity"]*100, linestyle="--", color="#475569", label="Static Disparity")
axes[1].set_title("Cross-Stratum Disparity (D) Trajectory")
axes[1].set_ylabel("Disparity (%)")
axes[1].legend()

plt.tight_layout()
fig.savefig(ARTIFACTS_DIR / "fig_window_trajectories.png", dpi=200, bbox_inches="tight")
plt.show()
"""),
        _code("""
pdf_path = generate_final_results_pdf(
    artifacts_dir=ARTIFACTS_DIR,
    output_pdf=REPORTS_DIR / "UA_DSG_CTTA_Final_Results_Report.pdf",
)
print(f"Final Results PDF generated successfully at: {pdf_path}")
print(f"PDF file size: {pdf_path.stat().st_size:,} bytes")
"""),
    ]
    _save_nb(cells, ROOT / "04_comparison_and_pdf_report.ipynb")


if __name__ == "__main__":
    build_nb1()
    build_nb2()
    build_nb3()
    build_nb4()
    print("Generated all 4 notebooks successfully.")
