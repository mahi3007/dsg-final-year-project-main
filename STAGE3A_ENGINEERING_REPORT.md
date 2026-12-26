# Stage 3A Engineering Completion & Pre-Stage-3B Close-Out Report (`v2_research`)

**Status:** **Stage 3A Close-Out Verification Complete — Stage 3B Still Stopped & Unlaunched (`allow_stage3b_execution=False`).**  
**Repository Base Commit:** `8b6d15f6df39a619ab12ea83b77eaec96567c7a8`  
**Audit Note:** Every test output, hash digest, git state, and package version below was measured after the final Stage 3A code/config edits (`pytest`: **`25 passed, 0 failed, 0 skipped` in `19.11s`**). All `13` tests in [`tests/test_v2_research.py`](file:///d:/dsg%20%20cta%20projet%20ctta/tests/test_v2_research.py) use deterministic synthetic fixtures (`_TinyV2CTC`, `_DummyV2Proc`) or real-data differential scorer checks; they verify software correctness, isolation boundaries, and internal consistency, not experimental WER findings.

---

## 1. Repository Cleanliness & Frozen Artifact Preservation Proof

All three required repository checks were executed verbatim after final edits:
- **`git status --short`:** Only `10` untracked Stage 3A / research documentation & `v2_research` files exist (`0` modified tracked files):
  - `?? APPTEK_DATASET_FEASIBILITY.md`
  - `?? CONTRIBUTION_AND_EXPERIMENT_PLAN.md`
  - `?? RELATED_WORK_AND_NOVELTY.md`
  - `?? RESEARCH_VALIDITY_AUDIT.md`
  - `?? STAGE3A_ENGINEERING_REPORT.md`
  - `?? V2_RESEARCH_PROTOCOL_SPEC.md`
  - `?? configs/v2_research.yaml`
  - `?? scripts/run_v2_research.py`
  - `?? src/ua_dsg_ctta/v2/`
  - `?? tests/test_v2_research.py`
- **`git diff --stat`:** Empty (`0` unstaged modifications to any tracked file).
- **`git diff --cached --stat`:** Empty (`0` staged modifications).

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
- **Independent Reimplementation Caveat:** `DMSUTABankAdapter` (`dmsuta_bank`) is a paper-faithful independent reimplementation of Wang et al. (EMNLP 2025, `Alg. 1`, `Eq. 1–5`; no official author code released); unit tests confirm internal Eq. 1–5 consistency, not equivalence to unreleased code.

---

## 3. Complete `v2_research` Reproducibility SHA-256 Manifest

Generated post-final-edit via `python scripts/run_v2_research.py --print-hashes` (Python `3.11.9`, Torch `2.11.0+cpu`, NumPy `2.4.6`, Pandas `2.3.3`, SciPy `1.16.1`, `jiwer 4.0.0`, `openai-whisper 20250625`, `more-itertools 11.2.1`):

| Path | SHA-256 Digest |
|---|---|
| [`configs/v2_research.yaml`](file:///d:/dsg%20%20cta%20projet%20ctta/configs/v2_research.yaml) | `c75d3a64b402784a09581b023c9d26ebd02fcd88d92e1784fca46472ab65f996` |
| [`V2_RESEARCH_PROTOCOL_SPEC.md`](file:///d:/dsg%20%20cta%20projet%20ctta/V2_RESEARCH_PROTOCOL_SPEC.md) | `1280527dcd6cf1131b53acb22b98f5839b1c241ddb6bb87e9588be066eadfa5a` |
| [`scripts/run_v2_research.py`](file:///d:/dsg%20%20cta%20projet%20ctta/scripts/run_v2_research.py) | `a91507a68d15b03071de79f059ae7a3303030cb843ccf38d55ded0c35955aaa0` |
| [`src/ua_dsg_ctta/v2/__init__.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/__init__.py) | `e7193d9ad76fa9b723ef5f37be43c95f6c7fcada52e9d4ccde964adf23ace156` |
| [`src/ua_dsg_ctta/v2/arms.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/arms.py) | `33c9e0830745aa70658a47ab4450fbb1ec505e79fed4f4a36697949223964089` |
| [`src/ua_dsg_ctta/v2/baselines.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/baselines.py) | `65d279c0d8b501ddc68e1d0d770771e18977538efdb06f47188c45c1a6f1c03a` |
| [`src/ua_dsg_ctta/v2/external.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/external.py) | `6ab54a5156a2decfafaee3846f5719f5954b9e6873382dad98bb948bb7667895` |
| [`src/ua_dsg_ctta/v2/gate.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/gate.py) | `051b136852e0fc0eaabac8df39a4bd31d5b816db3ca8e3d17691ab887b213cb2` |
| [`src/ua_dsg_ctta/v2/runner_v2.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/runner_v2.py) | `9b89f8fed0761206cfb9b32cf33cdcd8fac9cd44093927384de09fd946c9f1db` |
| [`src/ua_dsg_ctta/v2/state.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/state.py) | `a5c49093f590910779ff4ccdbbd84449cdada28272bef9e680c72c7791083ce0` |
| [`src/ua_dsg_ctta/v2/stats.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/stats.py) | `00063ba2a3fe9d99b9103778b70f7105fbaa852773d82f7fbe7901fe967a19ec` |
| Official `apptek:word_mappings.py` (`378` mappings) | `359f4699175281a6269155cab2c4f94ee49ecfe9ddf3cd0bc5e88e31ee5836b4` |

---

## 4. Bootstrap Multiplicity Scopes, Multi-Seed Decision Stability & Numerical Indeterminacy Guard

### 4.1 Explicit Separation of Online (`120`) vs Research (`600`) Multiplicity Families
Implemented in [`V2DsgConfig`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/gate.py#L20-L79) and `scope_role_disclosure()`:
- **Online Controller Family (`per_trajectory`, $m_{\text{tot}} = 8 \times 15 = 120$, $\alpha_{\text{hyp}} = 0.05/120 = 4.1667 \times 10^{-4}$, `99.9583%` UCB):** Controls FWER $\le 0.05$ across the 8 sequential windows of **one deployment trajectory**. Locked replicate count `B_gate = 200,000` (`83.3` expected tail draws) **plus mandatory borderline indeterminacy confirmation**.
- **Experiment-Wide Research Family (`cross_seed_experiment`, $m_{\text{tot}} = 5 \times 8 \times 15 = 600$, $\alpha_{\text{hyp}} = 0.05/600 = 8.3333 \times 10^{-5}$, `99.9917%` UCB):** Used **only** for post-hoc research sensitivity reporting (`n_bootstrap_cross_seed_sensitivity = 1,000,000` giving `83.3` upper-tail draws). It is explicitly **not** substituted as a separate online controller rule, and `200,000` is explicitly disallowed for `m=600` (`16.7` tail draws produced `0.217 pp` jitter on `ucb_d`).

### 4.2 Real-Canary 5-Seed Decision Stability (`B = 200,000`, `m = 120`) & Cross-Seed `m = 600` Convergence
Measured read-only on `results/full_gpu_v1/seed_42/` Canary Sentinel CSVs (`20` conversations, `775` clips):

**A. Per-Trajectory (`m = 120`, `B = 200,000`) Across `5` Independent RNG Seeds (`[42, 101, 202, 303, 404]`):**

| Transition | Decisions (`5/5` Match?) | `ucb_a` Range (`5` Seeds) | `ucb_worst_live` Range | `ucb_best_live` Range | `ucb_d` Range |
|---|---|---:|---:|---:|---:|
| `w2_to_w3` (`ua_dsg`) | `True` (`5/5` Accept) | `+0.0717% .. +0.0751%` | `+0.3092% .. +0.3503%` | `+0.3446% .. +0.3446%` | `+0.5659% .. +0.5759%` |
| `static_to_w6` (`ua_dsg`) | `True` (`5/5` Accept) | `+0.1920% .. +0.1962%` | `+0.2386% .. +0.2650%` | `+1.0339% .. +1.0339%` | `+0.5899% .. +0.5962%` |
| `static_to_nogate_w8` | `False` (`5/5` Reject) | **`+1.4892% .. +1.5125%`** *(boundary cross at `+1.500%`!)* | `+2.1359% .. +2.1359%` | `+2.2160% .. +2.2533%` | `+2.4133% .. +2.5043%` |
| `static_to_ungated_w8` | `False` (`5/5` Reject) | `+2.6300% .. +2.6382%` | `+4.4135% .. +4.4248%` | `+5.3237% .. +5.3237%` | `+3.8005% .. +4.1123%` |

**B. Cross-Seed Research Family (`m = 600`, `99.991667%` UCB) Replicate Sweep (`seed=42`):**

| Transition | `B = 200,000` (`16.7` tail) | `B = 500,000` (`41.7` tail) | `B = 1,000,000` (`83.3` tail) |
|---|---|---|---|
| `w2_to_w3` | `acc=True`, `ucb_a=+0.0877%`, `ucb_d=+0.6459%` | `acc=True`, `ucb_a=+0.0885%`, `ucb_d=+0.6504%` | `acc=True`, `ucb_a=+0.0898%`, `ucb_d=+0.6493%` |
| `nogate_w8` | `acc=False`, `ucb_a=+1.6377%`, `ucb_d=+3.1999%` | `acc=False`, `ucb_a=+1.6066%`, `ucb_d=+2.9830%` | `acc=False`, `ucb_a=+1.6068%`, `ucb_d=+2.9830%` |

**Key Empirical Finding & Fail-Closed Numerical Indeterminacy Guard:** On `nogate_w8` (`m=120, B=200k`), seed `404` gave `ucb_a = +1.4892% < +1.500%` while seeds `42, 101, 202, 303` gave `+1.5004%..+1.5125% > +1.500%`. Although `H11`–`H14` still rejected `nogate_w8`, this proved UCB jitter of `~0.012 pp` can straddle `+1.500%`. Therefore `evaluate_v2_dsg_gate` enforces **`mc_indeterminacy_tol = 0.0002` (`0.02 pp`)**: whenever all nominal criteria pass and any criterion has `0 <= margin - ucb < 0.02 pp`, the controller triggers an independent-seed bootstrap (`seed + 10_007`) and **fails closed** (`MC_NUMERICAL_INDETERMINACY`) unless both seeds clear the `0.02 pp` band. Verified by `test_gate_numerical_indeterminacy_fail_closed`.

---

## 5. Pre-Registered `+0.50 pp` Non-Inferiority Operating Characteristics (`N_conv = 21`)

Evaluated analytically via [`compute_ni_operating_characteristics`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/stats.py) using **zero Held-Out reads**, anchored strictly on observed `20`-conversation Canary Sentinel paired standard errors (`SE_vs_static`: `0.0489 pp` on `dsg w2->w3`, `0.0915 pp` on `dsg static->w6`, `0.2578 pp` on `nogate_w8`, `0.3479 pp` on `ungated_w8`):
- **Consistent Hypothesis & CI Duality (`stats.py`):** Primary NI comparison is locked as **`UA_DSG_vs_Static`** ($H_0: \text{WER}_{\text{UA-DSG}} - \text{WER}_{\text{Static}} \ge +0.50\text{ pp}$ vs $H_1: < +0.50\text{ pp}$). `H_0` is rejected at one-sided $\alpha_{\text{NI}} = 0.025$ iff `p_non_inferiority < 0.025` (equivalently two-sided 95% upper CI bound `< +0.50 pp`; critical limits at `N_conv = 21`: `SE_max = 0.2551 pp` under $z_{0.975} = 1.9600$, `0.2397 pp` under $t_{20, 0.975} = 2.0860$). Non-significance (`p_two_sided >= 0.05`) never counts as NI (`test_v2_statistics_probabilities_ni_duality_holm_and_usefulness`).

| Assumed True `N_conv=21` Paired SE | 95% Normal Halfwidth ($1.96\times\text{SE}$) | $t_{20}$ Halfwidth ($2.086\times\text{SE}$) | NI Power at $\Delta_{\text{true}} = 0.00\text{ pp}$ | NI Power at $\Delta_{\text{true}} = +0.10\text{ pp}$ | NI Power at $\Delta_{\text{true}} = +0.20\text{ pp}$ | Calibration Regime |
|---:|---:|---:|---:|---:|---:|---|
| `0.0489 pp` | `0.0958 pp` | `0.1020 pp` | `>99.99%` (`99.99%` $t$) | `>99.99%` | `>99.99%` | Observed Canary `dsg w2->w3` |
| `0.0915 pp` | `0.1793 pp` | `0.1909 pp` | `99.98%` (`99.96%` $t$) | `99.21%` (`98.89%` $t$) | `90.64%` (`88.35%` $t$) | Observed Canary `dsg static->w6` |
| `0.1500 pp` | `0.2940 pp` | `0.3129 pp` | `91.52%` (`89.39%` $t$) | `76.01%` (`71.93%` $t$) | `51.60%` (`46.57%` $t$) | Moderate variance assumption |
| `0.2000 pp` | `0.3920 pp` | `0.4172 pp` | `70.54%` (`66.06%` $t$) | `51.60%` (`46.57%` $t$) | `32.28%` (`27.90%` $t$) | High-variance boundary |
| `0.2578 pp` | `0.5053 pp` | `0.5378 pp` | `49.18%` (`44.18%` $t$) | `34.15%` (`29.65%` $t$) | `21.29%` (`17.82%` $t$) | Observed Canary `nogate_w8` (**underpowered at $\Delta=0$**) |
| `0.3479 pp` | `0.6819 pp` | `0.7257 pp` | `30.06%` (`25.82%` $t$) | `20.89%` (`17.46%` $t$) | `13.62%` (`11.05%` $t$) | Observed Canary `ungated_w8` (**underpowered at $\Delta=0$**) |

**Honest Interpretation:** With `N_conv = 21`, non-inferiority at `+0.50 pp` is well-powered (`>= 89%`) **only if** gated adaptation keeps paired SE below `0.15 pp` and true regression near `0.0–0.10 pp`. If continual drift inflates paired conversation SE to `>= 0.25 pp`, `+0.50 pp` NI cannot be reliably established at `0.00 pp` true delta unless adaptation actively improves WER (`Delta < 0`).

---

## 6. AppTek Scorer Parity Verification (`openai-whisper 20250625` + `word_mappings.py`)

Resolved cleanly prior to Stage 3B (no fallback scorer used):
- Installed pinned **`openai-whisper==20250625`** + **`more-itertools==11.2.1`** locally (`jiwer==4.0.0`).
- Loaded and hash-verified official HuggingFace `apptek-com/apptek_callcenter_dialogues/word_mappings.py` (`378` substitutions, SHA-256 `359f4699175281a6269155cab2c4f94ee49ecfe9ddf3cd0bc5e88e31ee5836b4`).
- Updated [`external.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/external.py) (`require_official_scorer_parity = True` default) and [`v2_research.yaml`](file:///d:/dsg%20%20cta%20projet%20ctta/configs/v2_research.yaml) to **fail closed (`RuntimeError`)** if `whisper.normalizers.EnglishTextNormalizer` or official `word_mappings.py` is absent.
- Verified exact differential parity against AppTek's `score.py` `jiwer.process_words` pipeline via `test_apptek_official_score_py_differential_parity_and_fail_closed` (including `"oh"` prediction removal, `wor~` half-word reference removal, Whisper time/contraction normalization, split-number joining `453 122 -> 453122`, and hesitation mappings).

---

## 7. Complete Rollback Hash-Invariance & Adversarial Held-Out Firewall Evidence

- **Complete Atomic Rollback (`state.py`):** Captures and restores trainable weights, AdamW `exp_avg`/`exp_avg_sq`/`step`, `StepLR` scheduler state, AMP `GradScaler` (`state_dict()` including `scale` & `_growth_tracker`), DMSUTA/DSUTA adapter mutable state (`bank_weights`, `bank_opts`, counts, `aug_rng`), standalone `np.random.Generator`, controller dict, Python/NumPy/Torch CPU/CUDA RNGs (CUDA RNG calls `torch.cuda.get_rng_state_all`/`set_rng_state_all` when CUDA is available; tested on Windows CPU via weights, AdamW moments, `StepLR`, `GradScaler("cpu")`, `aug_rng`, `np.random.Generator`, Python/NumPy/Torch CPU RNGs). `test_complete_atomic_rollback_all_mutable_states` proved SHA-256 digest mutation on update and **bit-identical SHA-256 hash restoration** (`compute_state_sha256(post_restore_snap) == sha_before`) alongside exact subsequent PRNG draws across all generators.
- **Adversarial Held-Out Firewall (`gate.py`, `stats.py`, `runner_v2.py`):** Beyond zero-influence invariance when Held-Out transcripts are scrambled, `test_architectural_heldout_firewall_and_counterfactual_isolation` explicitly tests adversarial spoofing attacks — disguising Held-Out `clip_id`/`conv_id` rows with `split="canary"`, injecting `offline_audit_only=True`, feeding `UnlabelledStreamBatch` raw transcripts, feeding `vault.unlabelled_eval_manifest()` into `CanaryEvalFrame`, and running `tier2_*` or unfrozen models on AppTek — confirming every attack raises `PermissionError`.

---

## 8. Complete Post-Edit `25`-Test Output (`pytest -v`, Exit `0`, `19.11s`)

Resolved Stage 3A TDD failures prior to final green run: (1) `normalize_text()` lowercase expectation (`"hello world"`), (2) `DSUTAAdapter.adapt_and_predict_fast` method name alignment, (3) `models.compute_parameter_drift(model, static_ref_snap)` 2-arg `float` signature, (4) in-memory `waveform` cache propagation inside `_run_window_stream_adapter`, (5) `DEFAULT_V2_CONFIG_PATH` argparse default in `scripts/run_v2_research.py`.

```text
collected 25 items

tests/test_v2_research.py::test_reconciled_9_arm_manifest_and_yaml_parity PASSED [  4%]
tests/test_v2_research.py::test_official_suta_loss_and_episodic_vs_csuta_reset PASSED [  8%]
tests/test_v2_research.py::test_dsuta_slow_lii_reset_zero_std_and_tier2_fast_steps PASSED [ 12%]
tests/test_v2_research.py::test_awmc_and_dmsuta_bank_internal_consistency PASSED [ 16%]
tests/test_v2_research.py::test_v2_dsg_15_hypotheses_ucb_checks_and_tail_stability PASSED [ 20%]
tests/test_v2_research.py::test_complete_atomic_rollback_all_mutable_states PASSED [ 24%]
tests/test_v2_research.py::test_architectural_heldout_firewall_and_counterfactual_isolation PASSED [ 28%]
tests/test_v2_research.py::test_v2_statistics_probabilities_ni_duality_holm_and_usefulness PASSED [ 32%]
tests/test_v2_research.py::test_apptek_connected_components_and_sealed_inference_guards PASSED [ 36%]
tests/test_v2_research.py::test_all_9_plus_2_arms_end_to_end_synthetic_smoke PASSED [ 40%]
tests/test_v2_research.py::test_gate_numerical_indeterminacy_fail_closed PASSED [ 44%]
tests/test_v2_research.py::test_apptek_official_score_py_differential_parity_and_fail_closed PASSED [ 48%]
tests/test_v2_research.py::test_ni_operating_characteristics_bounds PASSED [ 52%]
tests/test_ua_dsg_ctta.py::test_confident_blank_exclusion_and_empty_mask_safety PASSED [ 56%]
tests/test_ua_dsg_ctta.py::test_dynamic_blank_id_and_validation PASSED   [ 60%]
tests/test_ua_dsg_ctta.py::test_static_anchor_immutability_and_single_joint_step PASSED [ 64%]
tests/test_ua_dsg_ctta.py::test_complete_kl_batch_consumption PASSED     [ 68%]
tests/test_ua_dsg_ctta.py::test_transactional_rollback PASSED            [ 72%]
tests/test_ua_dsg_ctta.py::test_partition_disjointness_and_dyad_integrity PASSED [ 76%]
tests/test_ua_dsg_ctta.py::test_speaker_cluster_bootstrap_and_best_group_protection PASSED [ 80%]
tests/test_ua_dsg_ctta.py::test_identical_t0_predictions_and_edacc_cleaning PASSED [ 84%]
tests/test_ua_dsg_ctta.py::test_wer_and_disparity_metrics PASSED         [ 88%]
tests/test_ua_dsg_ctta.py::test_cv27_gpu_parity_fail_closed PASSED       [ 92%]
tests/test_ua_dsg_ctta.py::test_conversation_cluster_bootstrap_and_dyad_correlation PASSED [ 96%]
tests/test_ua_dsg_ctta.py::test_dsg_conversation_primary_speaker_sensitivity_and_multiseed PASSED [100%]

======================= 25 passed, 6 warnings in 19.11s =======================
```

---

## 9. Remaining Pre-Stage-3B Checklist

1. **Colab/Kaggle Runtime Provisioning:** Stage 3B runner on Kaggle/Colab must also have `openai-whisper==20250625`, `more-itertools`, `jiwer==4.0.0`, mounted exact `dsg_ctta_audio_only/` CV27 assets (`require_exact_cv27=true`), and CUDA RNG state verification (`torch.cuda.set_rng_state_all`) on actual GPU.
2. **Stage 3A Sync to GitHub (Optional Prior to Approval):** New `v2_research` files and this [`STAGE3A_ENGINEERING_REPORT.md`](file:///d:/dsg%20%20cta%20projet%20ctta/STAGE3A_ENGINEERING_REPORT.md) currently exist in the local workspace (`untracked`) until explicitly committed/pushed for remote inspection.
3. **Stage 3B Execution Locked:** `run_v2_suite(allow_stage3b_execution=False)` remains locked until explicit go-ahead is granted.
