# Stage 3A Engineering Completion & Pre-Stage-3B Close-Out Report (`v2_research` — Stage 3A.5 Corrections)

**Status:** **Stage 3A.5 Cached Manifest Source-Integrity, EDACC Inventory & SoundFile MP3 Verification Complete — Stage 3B Still Stopped & Unlaunched (`allow_stage3b_execution=False`).**  
**Repository Prior Commit:** `1155fe897448202e916d38d4c932774560149760` (`0bfdcce` -> `ad8f5df` -> `af1183d` -> `fc6c10e` -> `1155fe8` -> Stage 3A.5)  
**Audit Note:** Every test output, hash digest, git state, warning count, and package version below was measured after the final Stage 3A.5 code/config/test edits (`pytest`: **`37 passed, 6 warnings in 56.05s`**, `0` failed, `0` skipped). All `25` tests in [`tests/test_v2_research.py`](file:///d:/dsg%20%20cta%20projet%20ctta/tests/test_v2_research.py) use deterministic synthetic fixtures (`_TinyV2CTC`, `_TinyWaveform2DCTC`, `_DryRunTinyCTC`, `_DummyV2Proc`), monkeypatched HuggingFace loader calls, temporary `.mp3`/`.wav`/`.parquet` fixtures, or real-data differential scorer checks; they establish software behavior on tested fixtures and never claim WER or disparity improvements.

---

## 1. Repository Cleanliness & Frozen Artifact Preservation Proof

All repository checks were executed verbatim prior to updating this report (`git status --short`, `git diff --stat`):
- **`git status --short` (before Stage 3A.5 report edit):** `5` modified tracked files (`0` pre-existing `v1` files touched):
  - `M configs/v2_research.yaml`
  - `M src/ua_dsg_ctta/v2/__init__.py`
  - `M src/ua_dsg_ctta/v2/provenance.py`
  - `M src/ua_dsg_ctta/v2/runner_v2.py`
  - `M tests/test_v2_research.py`
  - *(Plus this Stage 3A.5 update to `STAGE3A_ENGINEERING_REPORT.md` staged explicitly alongside them.)*
- **`git diff --stat`:** `5 files changed, 743 insertions(+), 43 deletions(-)` pre-report-edit (`0` changes to `src/ua_dsg_ctta/*.py` `v1` files, `configs/experiment.yaml`, `results/full_gpu_v1/`, `results/cpu_pilot_v1/`, or `01..04` notebooks).

### Frozen Historical Artifact & Pre-Existing `v1` Source SHA-256 Digests (Unchanged)

| Frozen Historical Path | Bytes | SHA-256 Digest |
|---|---:|---|
| [`results/full_gpu_v1/suite_summary.json`](file:///d:/dsg%20%20cta%20projet%20ctta/results/full_gpu_v1/suite_summary.json) | `803,751` | `ca37e76a8ea00bd8d9b66ccb832b8cdc237b52e073a235e907abffa151abc028` |
| [`results/cpu_pilot_v1/suite_summary.json`](file:///d:/dsg%20%20cta%20projet%20ctta/results/cpu_pilot_v1/suite_summary.json) | `198,469` | `23c20256795d58521d2125101f0a3a68929e33c84c9ffc2038468f307d651000` |
| [`configs/experiment.yaml`](file:///d:/dsg%20%20cta%20projet%20ctta/configs/experiment.yaml) | `5,740` | `dd513f66cc995bd54635b98e40b052c2d132dbbcf3137ef5ecdca54accd211a2` |
| [`04_comparison_and_pdf_report.ipynb`](file:///d:/dsg%20%20cta%20projet%20ctta/04_comparison_and_pdf_report.ipynb) | `4,186` | `fa52944b7495945a315c872dcc571a6da17b36ed5059ebfc13db9612b41b2e51` |
| `src/ua_dsg_ctta/__init__.py` | — | `94a4d2f4bccf163231fe81caad4931d1beb156fddb6f5d90275c98b549d9d15e` |
| `src/ua_dsg_ctta/data.py` | — | `23ad53645155d21c6218b6ca902cc25425b26854b8dd46f38194a370dc67aa6a` |
| `src/ua_dsg_ctta/dsg.py` | — | `45e7efc3cb6ccbc235a7788087e013d2b8851e88a08e6abf0d5a487e2d1c8171` |
| `src/ua_dsg_ctta/metrics.py` | — | `c25792cd534f9ba78794444a8da68956eedf0300602faca1a3d5df5ba027536e` |
| `src/ua_dsg_ctta/models.py` | — | `2045377529dde185804d1a8e91ddd35a926820eaf1ebfb7563e5a2d9f213c4e6` |
| `src/ua_dsg_ctta/pdf_report.py` | — | `5cf7d409c91557c11a84a79278571179ddf39ea0cafa26fb16a54bb03605f9ae` |
| `src/ua_dsg_ctta/runner.py` | — | `4a04f653bc07c40bb51659a609beda961909cbecf4cfd974701778a1aaebb3db` |
| `src/ua_dsg_ctta/suta.py` | — | `0b6f5ce62af496ebb4d51a44846cd9fa6811649e4fb14c7523b38eb43322a832` |
| `artifacts/sentinel_refs.csv` | `42,030` | `1911b8d30ca1d58e341758b1870003c846715b287fb66b4ff8906ca678b983f2` |
| `artifacts/manifest_2000.csv` | `483,851` | `b6a8e351f6d9bddf1b754a4ea388458be109612de4c0e6daef5e2ffcbc9a0107` |

---

## 2. Final Reconciled Arm Manifest & Qualification (`8` Protocol-Matched + `1` Historical Bridge + `2` Tier 2 Refs)

In [`arms.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/arms.py) (`schema_version = "v2_arm_manifest_1.1"`) and [`v2_research.yaml`](file:///d:/dsg%20%20cta%20projet%20ctta/configs/v2_research.yaml):
- **`protocol_matched_v2_primary` (`8` arms, primary v2 scientific matrix):** `static`, `csuta`, `dsuta_slow`, `awmc`, `dmsuta_bank`, `ua_suta_nogate`, `ua_wer_gate`, `ua_dsg_ctta`. All `8` have `uses_test_clip_backprop = False` and share unified `v2` CV27 stream/seed/EDACC protocol.
- **`historical_bridge_comparator` (`1` comparator):** `legacy_ungated_continual`. Explicitly tagged `comparison_role = "historical_bridge_comparator"` — preserves `full_gpu_v1`'s `steps=2, bs=4, LN 0..11, tau_blank=1.0, unweighted MCC=0.30` hyperparameter regime as a historical bridge and is **not** conflated with protocol-matched SUTA/CSUTA baselines.
- **`tier2_target_utterance_reference` (`2` separate refs):** `tier2_episodic_suta` (`EpisodicSUTARunner`, `10` steps/clip) and `tier2_dsuta_full` (`DSUTAAdapter`, slow $\phi_w$ + `5` fast steps/clip). Excluded from the `9`-arm matrix and blocked by `PermissionError` on AppTek sealed evaluation.
- **DMSUTA-Inspired Independent Baseline (`dmsuta_bank`):** Updated in [`baselines.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/baselines.py), [`arms.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/arms.py), and [`v2_research.yaml`](file:///d:/dsg%20%20cta%20projet%20ctta/configs/v2_research.yaml) as **`"DMSUTA-Inspired Bank Baseline (Independent Implementation)"`** (`implementation_status: dmsuta_inspired_independent_reimplementation_no_official_code`, never claiming equivalence to unreleased EMNLP 2025 code):
  1. `conf_mult` corrected from `0.85` -> **`1.2`** (matching Table 5 $\gamma_c > 1.2$, capped at `0.99` when `conf0 > 0.825` so bounded probabilities $<1.0$ remain satisfiable); `var_mult = 6.0` (Table 6). Note: at utterance 0, source-equal bank member 0 naturally fails `c_0 >= 1.2 * c_0` and triggers Fig. 2 lazy bank slot activation.
  2. `n_augmentations` increased from `4` -> **`5`**, implementing all 5 named paper audio augmentations in `_augment_tensor`: volume perturbation `[0.75, 1.25]`, linear time-stretching `[0.95, 1.05]`, non-circular zero-padded time-shift, STFT complex-bin pitch-shift on 2D audio waveforms (deterministic fallback on tiny 3D synthetic test features), and soft-clipping `tanh` waveform distortion + sensor noise.
  3. Unreleased `Conf_i`/`Var_i` scale and $\epsilon_c/\epsilon_a$ maintenance limits (`max_updates=400, inactivity_limit=200`) remain explicitly documented implementation choices.
  4. **Stage 3A.2 Inference RNG & Parameter Isolation (`baselines.py`, `runner_v2.py`):** Split training augmentation RNG (`train_aug_rng`, aliased by `aug_rng`, `aug_seed=42`) from inference RNG via deterministic per-clip `SHA-256(f"{inf_seed}:{clip_id}")` seeding (`inf_seed=10007`), wrapped `predict_bank_inference()` to snapshot/restore caller `self.model` trainable weights and `training` mode in `finally:`, and computed `mean_entropy`, `blank_ratio`, and `mean_max_prob` directly from ensemble `mean_probs` (`metrics_source="ensemble_mean_probs"`) rather than a second leftover-member forward pass.

---

## 3. Complete `v2_research` Provenance Lock & SHA-256 Manifest

Generated via `python scripts/run_v2_research.py --print-hashes` after final Stage 3A.5 code/config/test edits (Python `3.11.9`, Torch `2.11.0+cpu`, NumPy `2.4.6`, Pandas `2.3.3`, SciPy `1.16.1`, `soundfile 0.14.0`, `libsndfile 1.2.2` with `mp3_supported=true`, `jiwer 4.0.0`, `openai-whisper 20250625`, `more-itertools 11.2.1`):

### Pinned Immutable Model & HuggingFace Dataset Revisions ([`provenance.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/provenance.py))

All `5` HuggingFace assets reject `None`/`main`/`latest` and require 40-char lowercase commit SHAs verified against HuggingFace Hub API (`hf_hub_download` / `from_pretrained` / `load_dataset` all receive explicit `revision`):
- **Model (`facebook/wav2vec2-base-960h`):** `22aad52d435eb6dbaf354bdad9b0da84ce7d6156` *(passed to both `Wav2Vec2Processor.from_pretrained` and `Wav2Vec2ForCTC.from_pretrained`; tensor `weight_sha256` recorded in manifest/receipt)*.
- **`edinburghcstr/edacc` (`validation`, `test`):** `d9ae7bd344f0562b766ec93ee5ce8f2f9568ce66`.
- **`apptek-com/apptek_callcenter_dialogues` (`leaderboard_shortform` + `word_mappings.py`):** `8e1faa723f9b65fccc1ffb701323ec707ceb3b97`.
- **`westbrook/English_Accent_DataSet` (`validation`, `test`):** `7b840c4249fdb79e196bef1f747bccde5eedb4fc`.
- **`ylacombe/english_dialects` (`train`):** `ed3d69abb765fd304ccdcc646ec6ca3c49740d15`.

| Path | SHA-256 Digest |
|---|---|
| [`configs/v2_research.yaml`](file:///d:/dsg%20%20cta%20projet%20ctta/configs/v2_research.yaml) | `9cf900f78a4a25e0d60b2d18ba0c5ddfeb233a29a44ec8b1572e679a091d1b49` |
| [`V2_RESEARCH_PROTOCOL_SPEC.md`](file:///d:/dsg%20%20cta%20projet%20ctta/V2_RESEARCH_PROTOCOL_SPEC.md) | `b3a909137234cd21681ee3269e64ea16399811cc7a126ccb4ed382ebde27cdd0` |
| [`scripts/run_v2_research.py`](file:///d:/dsg%20%20cta%20projet%20ctta/scripts/run_v2_research.py) | `067b9a9b243a94d06f9dd82ea9bf3f065e1b4604a7fc2689f8afa4c2935daa83` |
| [`src/ua_dsg_ctta/v2/__init__.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/__init__.py) | `4c8e3faa58a7d52aa690688fe2c024613415be4899a60de4899027e4f29b4944` |
| [`src/ua_dsg_ctta/v2/arms.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/arms.py) | `11e159281edb0111b8229a792322047038198dc1c9c0cf469429a85df887e6e5` |
| [`src/ua_dsg_ctta/v2/baselines.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/baselines.py) | `1c029ecd78ee9c101c4c7cb3f2c0c36b2fc863d6477e64bfdbcea4da679a8fcb` |
| [`src/ua_dsg_ctta/v2/external.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/external.py) | `5573d5331e50dc00903489554686130052c48161d1836ef22ce1257866f62493` |
| [`src/ua_dsg_ctta/v2/gate.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/gate.py) | `a7dfc560e9a6b26133b5c9a54a3ae1c9593e9a3a74e67bc1421f65fde8f42da6` |
| [`src/ua_dsg_ctta/v2/provenance.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/provenance.py) | `bd196357db2e4f481e4d1d0a906bf71339972734abdb2d5d89717eee4a7e9879` |
| [`src/ua_dsg_ctta/v2/runner_v2.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/runner_v2.py) | `5f28a48ca0d48e2bca1151fd0e29331723faece3eefd011812ee3471baef53af` |
| [`src/ua_dsg_ctta/v2/state.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/state.py) | `323e6281fd684e4926b3a02c26eaa355ed4bfc896c32b910e4bc6c3b64ef11bf` |
| [`src/ua_dsg_ctta/v2/stats.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/stats.py) | `14012bf5bcc6e68fbc76afeda16c97b98dd42c110bf38649eabfaed7b0534414` |
| [`tests/test_v2_research.py`](file:///d:/dsg%20%20cta%20projet%20ctta/tests/test_v2_research.py) | `13e7727b219077c7531968a3cb468fc9f116d071abeb2f0678ecd4849f810312` |
| Official `apptek:word_mappings.py` (`378` mappings) | `359f4699175281a6269155cab2c4f94ee49ecfe9ddf3cd0bc5e88e31ee5836b4` |

---

## 4. Bootstrap Multiplicity Scopes, Mixed-Stratum Design & Stability

### 4.1 Explicit Separation of Online (`120`) vs Research (`600`) Nominal Families
Implemented in [`V2DsgConfig`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/gate.py#L20-L79) and `scope_role_disclosure()`:
- **Multiplicity Caveat (`nominal_uniform_bonferroni_allocation`, `formal_fwer_proven=False`):** The uniform $W \times m$ Bonferroni $\alpha$-allocation below (`0.05 / 120` or `0.05 / 600`) is strictly a **nominal Bonferroni allocation**. Formal finite-sample FWER $\le 0.05$ is **not** claimed proven because the individual extreme-tail UCBs (`99.9583%` / `99.9917%`) are empirical percentiles over only `20` Canary conversations whose marginal finite-cluster tail coverage is unestablished.
- **Primary Bootstrap Unit (`unstratified_rejection` vs `rarest_block`) & Separated Accounting:** `9` of `20` Canary conversations (`EDACC-C02, C06, C11, C19, C22, C28, C33, C41, C44`) span multiple linguistic strata. `unstratified_rejection` (drawing $20$ conversations uniformly with replacement and rejecting empty-stratum draws) is locked as primary in `gate.py` & `stats.py`, with `rarest_block` retained only as secondary sensitivity. Stage 3A.2 separated genuinely invalid missing-stratum draws (`invalid_missing_stratum_draws`) from excess valid tail-chunk draws discarded after reaching `n_bootstrap` (`extra_valid_draws_discarded`):
  - Canary `B = 50,000` (`summarize_v2_paired_contrast`): `52,000` proposed = `381` invalid (`0.733%` true `invalid_rejection_rate`) + `50,000` retained + `1,619` discarded excess valid draws (`3.113%` `unused_valid_draw_fraction`, which previously inflated raw `rejection_rate` to `3.85%`).
  - Canary `B = 200,000` (`evaluate_v2_dsg_gate`): `202,000` proposed = `1,418` invalid (`0.702%` `invalid_rejection_rate`) + `200,000` retained + `582` discarded excess valid draws (`0.288%` `unused_valid_draw_fraction`).
- **Family Scopes:** **`per_trajectory`** (`120` looks, `99.9583%` UCB, `B_gate = 200,000`, `83.3` tail draws) governs single-trajectory gating with borderline indeterminacy confirmation; **`cross_seed_experiment`** (`600` hypotheses, `99.9917%` UCB, `B = 1,000,000`, `83.3` tail draws) is strictly post-hoc sensitivity reporting (`B = 200,000` is disallowed for `m=600` due to `16.7` tail draws giving `0.2335 pp` jitter on `nogate_w8`).

### 4.2 Real-Canary Stability Under `unstratified_rejection` (`B = 200,000` & `1,000,000`)
Measured read-only on `results/full_gpu_v1/seed_42/` Canary Sentinel CSVs (`20` conversations, `775` clips):

**A. Per-Trajectory (`m = 120`, `B = 200,000`, `unstratified_rejection`) Across `5` Seeds (`[42, 101, 202, 303, 404]`):**

| Transition | Decisions (`5/5` Match?) | `ucb_a` Range (`5` Seeds) | `ucb_worst_live` Range | `ucb_best_live` Range | `ucb_d` Range |
|---|---|---:|---:|---:|---:|
| `w2_to_w3` (`ua_dsg`) | `True` (`5/5` Accept) | `+0.1076% .. +0.1114%` | `+0.3802% .. +0.3802%` | `+0.4003% .. +0.4404%` | `+0.6775% .. +0.7073%` |
| `static_to_w6` (`ua_dsg`) | `True` (`5/5` Accept) | `+0.2655% .. +0.2775%` | `+0.3802% .. +0.3802%` | `+1.0601% .. +1.0601%` | `+0.7487% .. +0.7810%` |
| `static_to_nogate_w8` | `False` (`5/5` Reject) | `+1.5486% .. +1.5774%` | `+2.2491% .. +2.2491%` | `+2.3131% .. +2.3304%` | `+2.9670% .. +3.1429%` |
| `static_to_ungated_w8` | `False` (`5/5` Reject) | `+2.7452% .. +2.7636%` | `+5.6308% .. +6.9750%` | `+5.0613% .. +5.3237%` | `+5.5588% .. +6.2995%` |

**B. Cross-Seed Research Family (`m = 600`, `99.9917%` UCB, `unstratified_rejection`, `seed=42`):**

| Transition | `B = 200,000` (`16.7` tail) | `B = 500,000` (`41.7` tail) | `B = 1,000,000` (`83.3` tail) |
|---|---|---|---|
| `w2_to_w3` | `acc=True`, `ucb_a=+0.1308%`, `ucb_d=+0.8316%` | `acc=True`, `ucb_a=+0.1324%`, `ucb_d=+0.8474%` | `acc=True`, `ucb_a=+0.1314%`, `ucb_d=+0.8429%` |
| `static_to_nogate_w8` | `acc=False`, `ucb_a=+1.6840%`, `ucb_d=+3.5737%` | `acc=False`, `ucb_a=+1.6859%`, `ucb_d=+3.7420%` | `acc=False`, `ucb_a=+1.6860%`, `ucb_d=+3.8072%` |

**Fail-Closed Numerical Indeterminacy Guard:** Prior `rarest_block` diagnostics on `nogate_w8` showed Monte Carlo UCB jitter straddling `+1.500%` (`+1.4892%..+1.5125%`). Even though `unstratified_rejection` separates `nogate_w8` cleanly (`+1.5486%..+1.5774%`), `evaluate_v2_dsg_gate` retains **`mc_indeterminacy_tol = 0.0002` (`0.02 pp`)**: whenever all nominal criteria pass with any criterion inside `0 <= margin - ucb < 0.02 pp`, a second independent seed (`seed + 10_007`) must also clear the band or the gate fails closed (`MC_NUMERICAL_INDETERMINACY`). Verified by `test_gate_numerical_indeterminacy_fail_closed`.

---

## 5. Statistical Calibration & Exact Noncentral-$t$ `+0.50 pp` NI Operating Characteristics

Updated in [`stats.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/stats.py) (**zero Held-Out reads**; Canary leave-one-conversation-out jackknife paired SEs under `unstratified_rejection`: `0.0617 pp` on `dsg w2->w3`, `0.1114 pp` on `dsg static->w6`, `0.2605 pp` on `nogate_w8`, `0.4004 pp` on `ungated_w8`):
- **Explicit Interval & Test Nomenclature (`stats.py`):** Reports percentile (`ci_95`), pivotal/basic (`ci_95_basic`, replacing prior mislabelled `ci_95_centered`), and true cluster-jackknife BCa (`ci_95_bca`) intervals. Hypothesis tests distinguish cluster-jackknife `t` (`p_two_sided_cluster_t`, `df = N_conv - 1`), Hall-Wilson null-centered bootstrap (`p_two_sided_centered_hall_wilson`), and studentized bootstrap (`p_two_sided_studentized_boot`). For `UA_DSG_vs_Static` ($H_0: \text{WER}_{\text{UA-DSG}} - \text{WER}_{\text{Static}} \ge +0.50\text{ pp}$), NI is decided via **`ni_ucb_975_bca < +0.50 pp`** and **`ni_p_value_cluster_t < 0.025`**, whereas **`boot_prob_exceeds_ni_margin`** is strictly a descriptive exceedance probability (never a frequentist $p$-value).
- **Exact Noncentral-$t$ Power Calculation (`compute_ni_operating_characteristics`):** Replaced the prior Normal-CDF/`t`-critical hybrid with exact `scipy.stats.nct.cdf(-t_crit, df=20, nc=(Delta - margin) / SE)` (`t_{20,0.975} = 2.0860`, critical tolerable SE at $\Delta=0$: `0.2551 pp` Normal vs `0.2397 pp` $t_{20}$). At $\Delta_{\text{true}} = +0.50\text{ pp}$, exact Type-I error equals `0.0250` across all SE rows.

| Assumed True `N_conv=21` Paired SE | Normal Halfwidth | $t_{20}$ Halfwidth | Exact $nct$ Power ($\Delta=0.00$) | Exact $nct$ Power ($\Delta=+0.10$) | Exact $nct$ Power ($\Delta=+0.20$) | Calibration Regime |
|---:|---:|---:|---:|---:|---:|---|
| `0.0617 pp` | `0.1209 pp` | `0.1287 pp` | `>99.99%` (`>99.99%` $z$) | `>99.99%` | `99.61%` | Canary jackknife SE `dsg w2->w3` |
| `0.1114 pp` | `0.2183 pp` | `0.2324 pp` | `98.94%` (`99.43%` $z$) | `92.70%` | `72.64%` | Canary jackknife SE `dsg static->w6` |
| `0.1500 pp` | `0.2940 pp` | `0.3129 pp` | `88.68%` (`91.52%` $z$) | `71.80%` | `47.76%` | Moderate variance assumption |
| `0.2000 pp` | `0.3920 pp` | `0.4172 pp` | `66.23%` (`70.54%` $z$) | `47.76%` | `29.75%` | High-variance boundary |
| `0.2605 pp` | `0.5106 pp` | `0.5434 pp` | `44.71%` (`48.38%` $z$) | `30.93%` | `19.41%` | Canary jackknife SE `nogate_w8` (**underpowered**) |
| `0.4004 pp` | `0.7848 pp` | `0.8352 pp` | `22.05%` (`23.85%` $z$) | `15.67%` | `10.64%` | Canary jackknife SE `ungated_w8` (**underpowered**) |

**Honest Interpretation:** Accounting for the mixed-stratum jackknife SE increase (`0.1114 pp`) and exact `nct` finite-df distribution, `+0.50 pp` NI with `N_conv = 21` remains well-powered (`88.7%–98.9%` at $\Delta = 0.00\text{ pp}$) **only** when gated adaptation holds paired SE $\le 0.15\text{ pp}$ and true regression near $0.00\text{ pp}$. Under drift (`SE >= 0.25 pp`), $+0.50\text{ pp}$ NI at $\Delta = 0$ is underpowered (`<= 45%`).

---

## 6. AppTek Scorer Parity Verification (`openai-whisper 20250625` + `word_mappings.py`)

Resolved cleanly prior to Stage 3B (no fallback scorer used):
- Installed pinned **`openai-whisper==20250625`** + **`more-itertools==11.2.1`** locally (`jiwer==4.0.0`).
- Loaded and hash-verified official HuggingFace `apptek-com/apptek_callcenter_dialogues/word_mappings.py` (`378` substitutions, SHA-256 `359f4699175281a6269155cab2c4f94ee49ecfe9ddf3cd0bc5e88e31ee5836b4`).
- Updated [`external.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/external.py) (`require_official_scorer_parity = True` default) and [`v2_research.yaml`](file:///d:/dsg%20%20cta%20projet%20ctta/configs/v2_research.yaml) to **fail closed (`RuntimeError`)** if `whisper.normalizers.EnglishTextNormalizer` or official `word_mappings.py` is absent.
- Verified exact differential parity against AppTek's `score.py` `jiwer.process_words` pipeline via `test_apptek_official_score_py_differential_parity_and_fail_closed` (including `"oh"` prediction removal, `wor~` half-word reference removal, Whisper time/contraction normalization, split-number joining `453 122 -> 453122`, and hesitation mappings).

---

## 7. Bounded GPU Lifecycle, Cache-Hit Source Integrity, SoundFile MP3 Pin & Runner Architecture

- **CV27 Cached-Manifest Source-Integrity Verification (`provenance.py`, `Stage 3A.5`):** Replaced the shallow cache-hit branch in `build_v2_unlabelled_stream_manifest()` with `_validate_cached_cv27_stream_manifest()`, verifying every cached record's `source_path` existence and recomputed `source_sha256`, cached `.npy` existence and recomputed `npy_sha256`, `.prov.json` sidecar (`source_tag=="cv27_stream"`, `clip_id`, `source_sha256`, `npy_sha256`), `manifest_sha256`, `stream_seed`/row-count/exposed-clip exclusions, and recomputed `audio_content_sha256`. Any failure rejects and rebuilds cleanly; within-run hashing is memoized without losing disk-tamper sensitivity via call-local memos and `V2ValidationCache` whose keys embed source, NPY, CSV, and content digests (`test_cv27_manifest_cache_integrity_and_soundfile_mp3`).
- **EDACC Cached-Partition Integrity Verification (`provenance.py`, `Stage 3A.5`):** Added `_validate_cached_edacc_partitions()` to `build_edacc_v2_partitions()`, recomputing `canary_audio_content_sha256` and `heldout_audio_content_sha256`, verifying CSV digests (`canary_csv_sha256`, `heldout_csv_sha256`), all 6 clip/conversation/speaker counts, partition disjointness, non-exposure, every `.npy` against `npy_sha256`, and `.prov.json` sidecars; rejects on mismatch and rebuilds via pinned `revision=d9ae7bd344f0562b766ec93ee5ce8f2f9568ce66` (`test_edacc_cached_partition_integrity_rejects_csv_inventory_and_npy_tampering`).
- **SoundFile MP3 Pin & Hash-Bound Trajectory Memory Cache (`v2_research.yaml`, `provenance.py`, `runner_v2.py`, `Stage 3A.5`):** Pinned `soundfile==0.14.0` (`min_soundfile_version: "0.12.1"`, `min_libsndfile_version: "1.1.0"`, `require_mp3_codec_support: true`), added `validate_v2_soundfile_mp3_support()` logged in `collect_reproducibility_manifest()`, bound `_load_batch_tensors()` in-memory waveform caching via `_waveform_mem_cache_key(clip_id, source_sha256, npy_sha256)` (`test_runner_waveform_mem_cache_binds_source_and_npy_hashes`), and updated `_prepare_real_stage3b_inputs()` to pass each seed stream `s_df` to 3-argument `verify_partition_disjointness(can_raw, ho_raw, s_df, cfg=v1_cfg)`.
- **Path-Backed, Embedded-Bytes & Missing-Source Decoding (`provenance.py`, `Stage 3A.4`):** Added `decode_v2_hf_audio_entry()` and routed `load_dialects_v2_df()` (plus HF waveform materializers via `load_or_populate_hf_v2_waveform()`) through explicit 3-way `Audio(decode=False)` handling: decode embedded `bytes` when present, decode and resample from `path` when `bytes` is `None` and `path` exists, and fail closed with a descriptive error when both are missing (`test_hf_audio_decode_false_path_bytes_missing_and_dialects_loader`).
- **Revision- & Source-SHA-256-Aware Waveform Caches (`provenance.py`, `runner_v2.py`, `Stage 3A.4`):** Isolated HF waveform caches under `cache_audio/v2/{dataset}/{revision}/{clip_id}.npy` (`get_v2_revision_cache_path()`) with `.prov.json` provenance sidecars, added `load_v2_source_hashed_waveform()` verifying `source_sha256` and `npy_sha256` for local audio (CV27 / acoustic stress), and updated `_load_batch_tensors()` to load directly from verified `rec["filepath"]` and check `npy_sha256` instead of delegating to `v1`'s clip-ID-only `load_cached_waveform()` (`test_revision_and_source_hashed_waveform_caches_prevent_stale_reuse`).
- **Canonical Audio-Content Receipt Hashing (`provenance.py`, `runner_v2.py`, `Stage 3A.4`):** Added `compute_audio_collection_sha256()` and recorded canonical `audio_content_sha256` digests across `dataset_provenance` in `experiment_receipt.json` alongside CSV manifest digests (`test_stage3b_runner_dry_run_end_to_end_and_deferred_guard`).
- **Bounded GPU Model Lifecycle (`runner_v2.py`):** Eliminated the 54-model GPU retention bug. `run_v2_suite()` executes `primary_seed` (`42`) first, preserves frozen `seed 42` checkpoints + `DMSUTABankAdapter` solely for `_evaluate_external_sealed_suite()`, then immediately clears and releases (`_release_model_references`: `gc.collect()` + `torch.cuda.empty_cache()`) all `seed 42` models before running `seeds [101, 202, 303, 404]` and `acoustic_stress`. Each non-primary seed arm and stress arm compacts to `_compact_trajectory_for_deferred_eval()` (`heldout_final_pred_df`, `pre_rollback_cand_preds`, `window_logs`, `canary_final_df`) and releases its model/adapter right inside the loop, leaving empty retained-model maps across all 5 seeds and stress before `evaluate_deferred_heldout_suite()` (`test_compact_deferred_evaluation_works_without_model_objects` + `test_stage3b_runner_dry_run_end_to_end_and_deferred_guard`).
- **Acoustic Stress `6`-Window Gate Horizon (`v2_research.yaml`, `runner_v2.py`):** Primary CV27 gating preserves `n_windows=8` (`15 x 8 = 120` hypotheses), whereas `acoustic_stress` constructs a dedicated `stress_gate_cfg` (`n_windows=6` matching `W1..W6`, `15 x 6 = 90` hypotheses, $\alpha_{\text{hyp}} = 0.05/90$; verified by `test_stress_6_window_vs_primary_8_window_gate_horizons`).
- **Fail-Closed Bootstrap Underfill (`stats.py`, `gate.py`):** Strictly bounded proposal loops inside `max_attempts_factor * n_bootstrap` and updated `_unstratified_rejection_conv_bootstrap()` so **any** `collected < n_bootstrap` (including zero valid draws or partial collection at proposal limit) raises a descriptive `RuntimeError` instead of returning underfilled bootstrap arrays (`test_bootstrap_underfill_fail_closed_and_accounting_cases`).
- **Complete Atomic & Fail-Closed Rollback (`state.py`) + DMSUTA Isolation (`baselines.py`):** Preserved across Stage 3A.2/3A.3/3A.4 -> 3A.5 (`37` tests), maintaining bit-exact RNG/param isolation and deferred Held-Out scoring (`allow_stage3b_execution=False` default).

---

## 8. Complete Post-Edit `37`-Test Output (`pytest -v`, Exit `0`, `56.05s`)

All Stage 3A.5 edits were verified post-final-edit across `tests/test_v2_research.py` (`25` tests) and `tests/test_ua_dsg_ctta.py` (`12` tests):

```text
collected 37 items

tests/test_v2_research.py::test_reconciled_9_arm_manifest_and_yaml_parity PASSED [  2%]
tests/test_v2_research.py::test_official_suta_loss_and_episodic_vs_csuta_reset PASSED [  5%]
tests/test_v2_research.py::test_dsuta_slow_lii_reset_zero_std_and_tier2_fast_steps PASSED [  8%]
tests/test_v2_research.py::test_awmc_and_dmsuta_bank_internal_consistency PASSED [ 10%]
tests/test_v2_research.py::test_v2_dsg_15_hypotheses_ucb_checks_and_tail_stability PASSED [ 13%]
tests/test_v2_research.py::test_complete_atomic_rollback_all_mutable_states PASSED [ 16%]
tests/test_v2_research.py::test_cuda_rng_capture_and_restore_fail_closed PASSED [ 18%]
tests/test_v2_research.py::test_architectural_heldout_firewall_and_counterfactual_isolation PASSED [ 21%]
tests/test_v2_research.py::test_v2_statistics_probabilities_ni_duality_holm_and_usefulness PASSED [ 24%]
tests/test_v2_research.py::test_apptek_connected_components_and_sealed_inference_guards PASSED [ 27%]
tests/test_v2_research.py::test_all_9_plus_2_arms_end_to_end_synthetic_smoke PASSED [ 29%]
tests/test_v2_research.py::test_gate_numerical_indeterminacy_fail_closed PASSED [ 32%]
tests/test_v2_research.py::test_apptek_official_score_py_differential_parity_and_fail_closed PASSED [ 35%]
tests/test_v2_research.py::test_ni_operating_characteristics_bounds PASSED [ 37%]
tests/test_v2_research.py::test_dmsuta_inference_isolation_varied_lengths_and_trajectory_invariance PASSED [ 40%]
tests/test_v2_research.py::test_stage3b_runner_dry_run_end_to_end_and_deferred_guard PASSED [ 43%]
tests/test_v2_research.py::test_provenance_fail_closed_and_revision_passing PASSED [ 45%]
tests/test_v2_research.py::test_stress_6_window_vs_primary_8_window_gate_horizons PASSED [ 48%]
tests/test_v2_research.py::test_bootstrap_underfill_fail_closed_and_accounting_cases PASSED [ 51%]
tests/test_v2_research.py::test_compact_deferred_evaluation_works_without_model_objects PASSED [ 54%]
tests/test_v2_research.py::test_hf_audio_decode_false_path_bytes_missing_and_dialects_loader PASSED [ 56%]
tests/test_v2_research.py::test_revision_and_source_hashed_waveform_caches_prevent_stale_reuse PASSED [ 59%]
tests/test_v2_research.py::test_cv27_manifest_cache_integrity_and_soundfile_mp3 PASSED [ 62%]
tests/test_v2_research.py::test_edacc_cached_partition_integrity_rejects_csv_inventory_and_npy_tampering PASSED [ 64%]
tests/test_v2_research.py::test_runner_waveform_mem_cache_binds_source_and_npy_hashes PASSED [ 67%]
tests/test_ua_dsg_ctta.py::test_confident_blank_exclusion_and_empty_mask_safety PASSED [ 70%]
tests/test_ua_dsg_ctta.py::test_dynamic_blank_id_and_validation PASSED   [ 72%]
tests/test_ua_dsg_ctta.py::test_static_anchor_immutability_and_single_joint_step PASSED [ 75%]
tests/test_ua_dsg_ctta.py::test_complete_kl_batch_consumption PASSED     [ 78%]
tests/test_ua_dsg_ctta.py::test_transactional_rollback PASSED            [ 81%]
tests/test_ua_dsg_ctta.py::test_partition_disjointness_and_dyad_integrity PASSED [ 83%]
tests/test_ua_dsg_ctta.py::test_speaker_cluster_bootstrap_and_best_group_protection PASSED [ 86%]
tests/test_ua_dsg_ctta.py::test_identical_t0_predictions_and_edacc_cleaning PASSED [ 89%]
tests/test_ua_dsg_ctta.py::test_wer_and_disparity_metrics PASSED         [ 91%]
tests/test_ua_dsg_ctta.py::test_cv27_gpu_parity_fail_closed PASSED       [ 94%]
tests/test_ua_dsg_ctta.py::test_conversation_cluster_bootstrap_and_dyad_correlation PASSED [ 97%]
tests/test_ua_dsg_ctta.py::test_dsg_conversation_primary_speaker_sensitivity_and_multiseed PASSED [100%]

============================== warnings summary ===============================
torchvision/transforms/_functional_pil.py:245 DeprecationWarning: BILINEAR is deprecated and will be removed in Pillow 10
torchvision/transforms/_functional_pil.py:291 DeprecationWarning: NEAREST is deprecated and will be removed in Pillow 10
torchvision/transforms/_functional_pil.py:307 DeprecationWarning: NEAREST is deprecated and will be removed in Pillow 10
torchvision/transforms/_functional_pil.py:324 DeprecationWarning: BICUBIC is deprecated and will be removed in Pillow 10
importlib._bootstrap:241 DeprecationWarning: builtin type SwigPyPacked has no __module__ attribute
importlib._bootstrap:241 DeprecationWarning: builtin type SwigPyObject has no __module__ attribute
(plus collection-time RequestsDependencyWarning: urllib3 2.8.1 vs chardet/charset_normalizer; post-session sys:1 swigvarlink warning)

======================= 37 passed, 6 warnings in 56.05s =======================
```

---

## 9. Remaining Pre-Stage-3B GPU Pre-Flight Requirements (CPU Limitations Explicitly Noted)

1. **Mandatory Real-GPU Pre-Flight (Not Testable on This CPU-Only Machine):**
   - **Live CUDA RNG capture/restore parity check** on actual target GPU hardware (`torch.cuda.is_available()==True` -> exact subsequent CUDA tensor draw equality after `restore_rng_state`).
   - **Pinned-dataset loading pre-flight** using the actual CV27 `.mp3` files (`soundfile==0.14.0` + `libsndfile >= 1.1.0` MP3 decode verification) and external dataset audio (`edinburghcstr/edacc`, `apptek-com/apptek_callcenter_dialogues`, `westbrook/English_Accent_DataSet`, `ylacombe/english_dialects`, plus `openai-whisper==20250625`, `more-itertools==11.2.1`, `jiwer==4.0.0`), without adaptation or Held-Out transcript scoring.
   - **One-window FP32 Wav2Vec2 smoke test on the `16-GB` T4 GPU**, recording peak VRAM under the bounded model lifecycle.
2. **Stage 3B Execution Still Locked:** `allow_stage3b_execution=False` remains locked until explicit go-ahead after these real-runtime checks.
