# UA-DSG-CTTA: Utility-Aware Disparity-Safe Continual Test-Time Adaptation for Accent-Robust ASR

**Final-Year B.Tech Capstone Project (2023–2027)**  
**Department of Computer Science & Engineering, S.R.K.R. Engineering College (Autonomous), Bhimavaram**

- **Team:** Addepalli Rajitha (`23B91A6104`), Gudipalli Venkata Akhil Kumar (`23B91A6157`), Chikkala Sri Vinayak (`23B91A6125`), Durga Satya Saatwik (`23B91A6142`)
- **Guide:** Sri. L. V. Srinivas, Assistant Professor

---

## Problem Statement

Pretrained automatic speech recognition (ASR) models such as `facebook/wav2vec2-base-960h` exhibit substantial accuracy gaps across English accents, particularly for Irish and non-native (L2) speakers. Continual Test-Time Adaptation (CTTA) adapts a deployed model online using unlabelled incoming speech, but standard **ungated** entropy-minimization methods (such as SUTA) suffer from three failure modes over sequential windows:

1. **Over-confident collapse & parameter drift:** Repeated unsupervised updates sharply reduce frame entropy, increase blank-token emission, and move LayerNorm parameters far from the pretrained anchor.
2. **Unmonitored subgroup regression:** Aggregate WER improvements can mask regressions on specific accent cohorts, leaving cross-accent disparity unguarded.
3. **Irreversible bad updates:** Without transactional checkpointing and rollback, a harmful adaptation window degrades all future stream predictions.

---

## What We Are Working On

We designed and evaluated **UA-DSG-CTTA** (*Utility-Aware Disparity-Safe Continual Test-Time Adaptation*), a controlled CTTA framework built around `facebook/wav2vec2-base-960h` (94.4M total parameters):

- **Targeted Lower-Layer LayerNorm Adaptation:** Restricts updates to `feature_projection` and `encoder.layers.0..5` LayerNorm parameters (`19,456` trainable parameters vs. `40,448` across all LayerNorms in Ungated SUTA), preserving upper orthographic/semantic representations against pseudo-label drift.
- **Entropy-Band Filtering & Ambiguity Masking:** Selects mid-uncertainty stream utterances (`tau_low=0.058`, `tau_high=0.32`, `max_utt_blank_guard=0.94`) and masks high-entropy frames (`max_frame_entropy=0.45`) during masked CTC Entropy Minimization + non-blank Minimum Class Confusion (`mcc_weight=0.45`).
- **Clean-Speech & Drift Preservation:** Applies Static-KL preservation on confident utterances (`tau_kl=0.050`, `kl_weight=0.18`), L2 anchor regularization toward the static weights (`anchor_weight=0.010`), and per-window learning-rate decay (`lr=4.5e-5`, `lr_decay_power=1.0`).
- **Disparity Safety Gate (DSG) with Exact Rollback:** After each adaptation window, evaluates the candidate model against both the frozen **Static** model and the **Live** model on a held-out Sentinel Panel using a paired stratified bootstrap (`B=1,000`, `seed=42`, `M=8` hypotheses, Bonferroni-adjusted `α=0.00625`, one-sided `99.375%` simultaneous UCB):
  - **Event A:** Overall WER non-regression vs. Static (`point ≤ 0` and `UCB ≤ +1.2%`)
  - **Event B:** Overall WER non-regression vs. Live (`point ≤ 0` and `UCB ≤ +1.2%`)
  - **Event C (×5 strata):** Per-accent non-regression vs. Live (`point ≤ +0.5%` and `UCB ≤ +3.0%` for each of the 5 accents)
  - **Event D:** Cross-accent disparity $D = \max_g \text{WER}_g - \min_g \text{WER}_g$ non-regression vs. Live (`point ≤ 0` and `UCB ≤ +3.5%`)
  - Any window failing a check triggers an **exact transactional rollback** of both model weights and optimizer state.

### Ongoing & Next Work
- Scaling evaluation beyond the 4-window (2,000-clip) benchmark to longer continual streams and additional accent strata (including Indian and broader L2 cohorts).
- Reducing wall-clock overhead of UA-DSG-CTTA adaptation and bootstrap gating on CPU/GPU hardware.
- Investigating stricter Irish-stratum protection and automated threshold calibration to improve utility without triggering unnecessary rollbacks.

---

## Experimental Setup & Data Provenance

| Component | Details |
| --- | --- |
| **Total Evaluated Clips** | `2,000` validated English speech clips (`seed=42`) |
| **Sentinel Panel (Evaluation)** | `400` clips from `westbrook/English_Accent_DataSet` (VCTK, EDACC, VoxPopuli) with **real human ground-truth transcripts** and **self-reported accent labels** balanced across 5 strata: `American`, `English`, `Irish`, `Scottish`, `L2_NonNative` (80 clips each) |
| **Adaptation Stream (Unlabelled)** | `1,600` clips from Common Voice 27.0 (`K=4` sequential windows, 400 clips/window; 100% speaker- and corpus-disjoint from the Sentinel Panel) |
| **Backbone Model** | `facebook/wav2vec2-base-960h` (94.4M total params; Ungated SUTA trains `40,448` LayerNorm params; UA-DSG-CTTA trains `19,456` lower LayerNorm params) |
| **Raw Stream Audio Note** | The full unlabelled audio folder (`dsg_ctta_audio_only/`, ~1.47 GB) is excluded via `.gitignore`; the 400-clip Sentinel audio panel is included under `artifacts/sentinel_audio/`. |

---

## Results

All metrics below are computed directly from the saved run artifacts (`artifacts/static_summary.json`, `artifacts/suta_windows.json`, and `artifacts/ua_dsg_gate_log.json`).

### 1. Overall Comparison (400-Clip Real-Accent Sentinel Panel)

| Method / Arm | Sentinel WER | Disparity ($D$) | Mean Entropy | Blank Ratio | Param Drift (L2) | Gate Accept |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Static (`wav2vec2-base-960h`)** | 20.78% | 29.89% | 0.0861 | 67.86% | 0.0000 | N/A (Frozen) |
| **Ungated SUTA (CTTA)** | **20.32%** | 28.73% | 0.0393 | 69.49% | 0.7275 | 4 / 4 (Ungated) |
| **UA-DSG-CTTA (Ours)** | 20.40% | **28.57%** | **0.0797** | **67.88%** | **0.1418** | 3 / 4 |

**Key findings in the evaluated 4-window configuration:**
- Compared with the frozen **Static** baseline, **UA-DSG-CTTA** reduced overall Sentinel WER by **−0.38 pp** (`20.78% → 20.40%`) and lowered cross-accent disparity by **−1.32 pp** (`29.89% → 28.57%`).
- Compared with **Ungated SUTA**, **UA-DSG-CTTA** achieved the **lowest cross-accent disparity** (`28.57%` vs. `28.73%`, −0.16 pp), **~5.1× smaller L2 parameter drift** (`0.1418` vs. `0.7275`), and preserved CTC calibration closely to Static (mean entropy `0.0797` vs. Static `0.0861`, whereas SUTA collapsed to `0.0393`; blank ratio `67.88%` vs. Static `67.86%`, whereas SUTA rose to `69.49%`).
- **Trade-off:** Ungated SUTA finished with a slightly lower final pooled WER (`20.32%` vs. `20.40%`, −0.08 pp), because UA-DSG-CTTA conservatively constrained parameter updates and rolled back Window 2.

### 2. Per-Stratum Sentinel WER Breakdown

| Accent Stratum | Static WER | Ungated SUTA WER | UA-DSG-CTTA WER | Ours vs. Static | Ours vs. SUTA |
| --- | :---: | :---: | :---: | :---: | :---: |
| **American** | 6.39% | 6.39% | 6.55% | +0.16 pp | +0.16 pp |
| **English** | 9.22% | 8.74% | 8.90% | −0.32 pp | +0.16 pp |
| **Irish** | 23.81% | 24.24% | 24.24% | +0.43 pp | +0.00 pp |
| **L2_NonNative** | 36.28% | 35.12% | 35.12% | **−1.16 pp** | +0.00 pp |
| **Scottish** | 12.34% | 11.81% | 11.99% | −0.36 pp | +0.18 pp |

### 3. Disparity Safety Gate (DSG) Window-by-Window Audit

| Window | Decision | Cand WER | Live WER | Cand Disp. | Event A | Event B | Event C | Event D | Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **W1** | `ACCEPT` | 20.43% | 20.78% | 28.82% | PASS | PASS | PASS | PASS | Drift L2: `0.1028` |
| **W2** | `REJECT (ROLLBACK)` | 20.37% | 20.43% | 28.57% | PASS | PASS | **FAIL** | PASS | Irish point diff `+0.58 pp` > `+0.50 pp` guard |
| **W3** | `ACCEPT` | 20.40% | 20.43% | 28.66% | PASS | PASS | PASS | PASS | Drift L2: `0.1257` |
| **W4** | `ACCEPT` | 20.40% | 20.40% | 28.57% | PASS | PASS | PASS | PASS | Drift L2: `0.1418` |

### 4. Visual Comparison & Adaptation Trajectories

![Per-stratum WER and overall WER vs disparity comparison](artifacts/fig_comparison_overview.png)

![Overall WER and cross-stratum disparity trajectories across windows](artifacts/fig_window_trajectories.png)

> Full compiled PDF report: [reports/UA_DSG_CTTA_Final_Results_Report.pdf](reports/UA_DSG_CTTA_Final_Results_Report.pdf)

---

## Project Structure

- `src/ua_dsg_ctta/` — Core Python package:
  - `data.py`: Deterministic 2,000-clip curation, audio validation, SHA-256 manifest, Sentinel (400 real-accent clips) vs. Stream (1,600 unlabelled clips, `K=4` windows) split.
  - `models.py`: `facebook/wav2vec2-base-960h` loader, configurable LayerNorm parameter isolation (`max_layer`), transactional state snapshot & exact rollback.
  - `suta.py`: Masked CTC Entropy Minimization + non-blank Minimum Class Confusion (MCC), entropy-band utterance selection, Static-KL preservation, and blank/non-finite guards.
  - `dsg.py`: Disparity Safety Gate (Events A, B, C, D) with `M=8` multiplicity-adjusted `99.375%` one-sided paired stratified bootstrap UCB (`B=1,000`).
  - `metrics.py`: Pooled WER, per-stratum WER, max–min disparity $D$, CTC frame entropy, and blank ratio.
  - `runner.py`: Experiment runners for Static, Ungated SUTA, and UA-DSG-CTTA.
  - `pdf_report.py`: ReportLab final results PDF generator.
- `scripts/` — [run_all_experiments.py](scripts/run_all_experiments.py) and [build_notebooks.py](scripts/build_notebooks.py).
- `tests/test_ua_dsg_ctta.py` — Unit and research-validity tests.
- `artifacts/` — Saved manifests, CSV/JSON results, plots, and the 400-clip `sentinel_audio/` subset.
- `reports/` — Generated PDF results report.
- `01_static_baseline.ipynb` — 2,000-clip curation & Static `wav2vec2-base-960h` baseline.
- `02_suta_ctta.ipynb` — Ungated SUTA continual adaptation across `K=4` windows.
- `03_our_approach_ua_dsg_ctta.ipynb` — Proposed UA-DSG-CTTA with transactional accept/reject & rollback.
- `04_comparison_and_pdf_report.ipynb` — Side-by-side comparison, plots, and PDF generation.

---

## Quick Start

```powershell
python tests\test_ua_dsg_ctta.py
python scripts\run_all_experiments.py
jupyter nbconvert --to notebook --execute --inplace 01_static_baseline.ipynb 02_suta_ctta.ipynb 03_our_approach_ua_dsg_ctta.ipynb 04_comparison_and_pdf_report.ipynb
```
