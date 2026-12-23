# UA-DSG-CTTA: Utility-Aware Disparity-Safe Continual Test-Time Adaptation for Accent-Robust ASR

**Final-Year B.Tech Capstone Project (2023–2027)**  
**Department of Computer Science & Engineering, S.R.K.R. Engineering College (Autonomous), Bhimavaram**  
- **Team:** Addepalli Rajitha (`23B91A6104`), Gudipalli Venkata Akhil Kumar (`23B91A6157`), Chikkala Sri Vinayak (`23B91A6125`), Durga Satya Saatwik (`23B91A6142`)
- **Guide:** Sri. L. V. Srinivas, Assistant Professor

## Project Structure
- `src/ua_dsg_ctta/` — Core Python package:
  - `data.py`: Deterministic 2,000-clip curation, audio validation, SHA-256 manifest, 5 unsupervised acoustic strata (`Stratum_0`..`Stratum_4`), Sentinel (400) vs. Stream (1,600, $K=4$ windows) split.
  - `models.py`: `facebook/wav2vec2-base-960h` loader, LayerNorm parameter isolation (`40,448` trainable params), transactional state snapshot & exact rollback.
  - `suta.py`: Masked CTC Entropy Minimization + Minimum Class Confusion (MCC) with blank-dominance and non-finite guards.
  - `dsg.py`: Disparity Safety Gate (Events A, B, C, D) with $M=8$ multiplicity-adjusted 99.375% one-sided paired stratified bootstrap UCB ($B=1000$).
  - `metrics.py`: Pooled WER, per-stratum WER, max-min disparity $D$, CTC frame entropy, blank ratio.
  - `runner.py`: Experiment runners for Silver-Standard Teacher, Static, Ungated SUTA, and UA-DSG-CTTA.
  - `pdf_report.py`: ReportLab final results PDF generator.
- `tests/test_ua_dsg_ctta.py` — Unit & research-validity tests.
- `01_static_baseline.ipynb` — 2,000-clip curation & Static `wav2vec2-base-960h` baseline.
- `02_suta_ctta.ipynb` — Ungated SUTA continual adaptation across $K=4$ windows.
- `03_our_approach_ua_dsg_ctta.ipynb` — Proposed UA-DSG-CTTA with transactional accept/reject & rollback.
- `04_comparison_and_pdf_report.ipynb` — Side-by-side comparison, plots, and final PDF generation (`reports/UA_DSG_CTTA_Final_Results_Report.pdf`).

## Quick Start
```powershell
python tests\test_ua_dsg_ctta.py
python scripts\run_all_experiments.py
jupyter nbconvert --to notebook --execute --inplace 01_static_baseline.ipynb 02_suta_ctta.ipynb 03_our_approach_ua_dsg_ctta.ipynb 04_comparison_and_pdf_report.ipynb
```
