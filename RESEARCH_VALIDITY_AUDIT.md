# Research Validity & Scientific Audit — UA-DSG-CTTA

**Audit Scope:** Read-only scientific audit of frozen run `full_gpu_v1` against repository implementation [`8b6d15f6df39a619ab12ea83b77eaec96567c7a8`](https://github.com/mahi3007/dsg-final-year-project-main/commit/8b6d15f6df39a619ab12ea83b77eaec96567c7a8) (built on `acb4fca` and `fc4fa3b`) and preliminary pilot `cpu_pilot_v1` (`813fd8b`).  
**Primary Purpose:** Determine which empirical and methodological claims are scientifically defensible for an established international ASR conference (Interspeech / ICASSP / IEEE ASRU) or journal, reconcile numerical inconsistencies, expose statistical/protocol limitations, and define the minimum prioritized real-data experiments needed next.  
**Verification Standard:** Every number, symbol, config field, and behavioral statement below is directly verified from repository source files, frozen CSV/JSON outputs, read-only recomputation scripts executed on frozen outputs, or cited primary paper summaries; anything not directly verified (such as equation-level internals of DSUTA/DMSUTA not shown in search summaries) is explicitly flagged as *unverified*.

---

## Executive Verdict

- **For an internal / B.Tech engineering project:** The implementation fixes major technical flaws (immutable static anchor `theta_0`, blank-masked phonetic SUTA objective, dynamic `blank_id` exclusion in MCC, joint single-step optimization with full KL consumption, conversation-level EDACC separation, exact transactional rollback, and honest reporting of `+0.09 pp` non-improvement over Static).
- **For an established international ASR conference or journal:** **Not yet submission-ready without targeted remediation.** Five core research-level gaps block strong publication claims today:
  1. **Cross-corpus mismatch masquerading as CTTA:** Adaptation streams use **Common Voice 27** read/monologue speech (`3,200` clips/seed), whereas Canary and Held-Out use **EDACC** spontaneous dyadic conversations. Zero unexposed EDACC conversations remain to construct a clean target-domain adaptation stream.
  2. **Supervised Canary dependence:** The DSG controller requires human reference transcripts on `20` conversations (`775` clips) across every candidate step; the system is *unlabelled continual adaptation with supervised safety gating*, not label-free TTA.
  3. **Statistical multiplicity & finite-sample distortion:** Within-window Bonferroni (`m = 11`) omits `pass_worst` / `pass_best` from `m`, leaves those two checks point-only without UCB bounds, and does not control family-wise error across `8` sequential windows (`24` gate tests across `3` seeds) reusing the same Canary conversations. Paired bootstrap disparity (`+0.59 pp`) diverges from observed disparity (`+1.45 pp`) due to finite-sample convexity (`+3.98` to `+4.85 pp` upward Jensen bias across small `4`–`8` conversation strata).
  4. **Sparse held-out cluster power & low gate pass rate:** `UK_British_Isles` (`4` conversation blocks, `5` speakers) and `US_Mainstream` (`4` conversation blocks, `8` speakers) are small clusters, and `UA-DSG-CTTA` rejects `20/24` main windows while each of its `4` accepted steps regresses slightly on held-out test (`+0.023` to `+0.091 pp`).
  5. **Missing stronger continual-ASR baselines & external adapted evaluations:** **DSUTA (EMNLP 2024)** and **DMSUTA (EMNLP 2025)** have not yet been implemented or benchmarked, and the supplementary Westbrook / `english_dialects` runs evaluated **Static ASR only** (no adapted arms).

---

## 1. Verified Current Experimental Facts

All metrics and asset counts below were verified directly against [`results/full_gpu_v1/suite_summary.json`](file:///d:/dsg%20%20cta%20projet%20ctta/results/full_gpu_v1/suite_summary.json), [`configs/experiment.yaml`](file:///d:/dsg%20%20cta%20projet%20ctta/configs/experiment.yaml), [`results/edacc_61_conversations_inventory.csv`](file:///d:/dsg%20%20cta%20projet%20ctta/results/edacc_61_conversations_inventory.csv), and frozen per-seed CSV outputs.

### 1.1 Dataset Partitions & Contamination Exclusions (`full_gpu_v1`)
- **Primary EDACC Source ([`data.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/data.py), [`suite_summary.json`](file:///d:/dsg%20%20cta%20projet%20ctta/results/full_gpu_v1/suite_summary.json)):** `edinburghcstr/edacc` Hugging Face `validation` + `test` splits (`19,137` raw rows; verified `hf_val_test_speaker_overlap = 0`, `hf_val_test_conv_overlap = 0`). `18` previously exposed conversations (`22` speakers from `artifacts/sentinel_refs.csv` plus all dyadic partners) and `2` `"Don't know"` accent conversations (`EDACC-C10`, `EDACC-C24`) were removed (`fetch_edacc_metadata_inventory`), leaving **`41` eligible conversations (`82` speakers, `9,106` clips after duration/word filtering)**.
- **Conversation-Disjoint Partitioning (`assign_conversations_to_partitions`, [`data.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/data.py)):**
  - **Canary Sentinel (DSG monitoring only):** `775` clips (`11,037` reference words; Static errors = `6,033`; Static Canary WER = **`54.6616%`**; Disparity = **`22.7955%`**), spanning `20` conversations and `40` speakers (`472` HF `validation` + `303` HF `test`).
  - **Unseen Held-Out Test (final reporting only):** `944` clips (`13,129` reference words; Static errors = `7,272`; Static Held-Out WER = **`55.3888%`**; Disparity = **`7.8043%`**), spanning `21` conversations and `42` speakers (`485` HF `test` + `459` HF `validation`).
  - **Verified Disjointness:** `0` clip overlap, `0` speaker overlap, `0` conversation overlap, `0` exposed-conversation overlap. Notice `20 + 21 = 41` exhausts 100% of eligible EDACC conversations.
- **EDACC Linguist-Standardized Strata (`configs/experiment.yaml:17-29`):** Mapped strictly from the EDACC `accent` column (`never l1`):
  - **Held-Out appearances:** `ExpandingCircle_L2` (`20` speakers / `12` convs appearing / `226` clips / `3,053` ref words), `OuterCircle_English` (`9` spk / `5` convs / `255` clips / `3,280` ref words), `UK_British_Isles` (`5` spk / `4` convs / `240` clips / `3,771` ref words), `US_Mainstream` (`8` spk / `7` convs / `223` clips / `3,025` ref words). Note that speaker counts sum to `42` while conversation appearances sum to `28 > 21` due to `7` cross-stratum dyadic conversations.
  - **Held-Out rarest-stratum bootstrap block ownership:** `ExpandingCircle_L2: 8`, `OuterCircle_English: 5`, `UK_British_Isles: 4`, `US_Mainstream: 4` (sum = `21`).
  - **Canary rarest-stratum bootstrap block ownership:** `ExpandingCircle_L2: 7`, `OuterCircle_English: 5`, `UK_British_Isles: 4`, `US_Mainstream: 4` (sum = `20`; `9/20` mixed-stratum conversations).
- **Unlabelled Adaptation Stream:** Exact local Common Voice 27 unexposed pool (`17,375` `.mp3` files remaining after removing `1,600` exposed manifest clips; `require_exact_cv27: true`, `allow_hf_fallback: false`). Each seed draws `8 windows × 400 clips = 3,200 clips` across stream seeds `[42, 101, 202]`.

### 1.2 Architecture, Losses & Execution Verification
- **Model & Trainable Parameters ([`models.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/models.py#L61-L172)):** `facebook/wav2vec2-base-960h` (`target_sr = 16000`, dynamically validated `blank_id = 0`). `Ungated SUTA` adapts `40,448` LayerNorm parameters (`feature_projection` + transformer blocks `0..11`, `steps_per_batch = 2`). `UA-SUTA (No Gate)` and `UA-DSG-CTTA (Full)` restrict updates via `max_layernorm_layer = 5` (`19,456` LayerNorm parameters, `steps_per_batch = 1`), keeping lower CNN, blocks `6..11`, and CTC head frozen.
- **Joint Objective & Batching ([`suta.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/suta.py#L1-L299), [`runner.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/runner.py#L60-L450)):**
  - Verified Seed 42 Window 1 mechanics: `Ungated SUTA` adapted all `400/400` clips (`96,102` valid frames, `65,675` blank-predicted frames [`68.3%`], `0` confident blanks excluded, `0` KL clips). `UA-SUTA` and `UA-DSG-CTTA` used explicit fixed thresholds (`tau_low = 0.050`, `tau_high = 0.45`, `tau_kl = 0.050`, `max_utt_blank = 0.94`), selecting `300` adapt clips (`75` batches) + `100` KL clips (`25` batches, **`25/25 = 100%` unique KL batch consumption**), excluding `46,677–46,685` confident blank frames and `5,163–5,166` high-entropy frames out of `73,518` valid frames (`21,667–21,678` phonetic frames retained).
  - Pre-adaptation equivalence: `t0_pre_adaptation_mismatches = 0` across all arms and seeds (`phase1_preflight_report.json` & `suite_summary.json`).
  - Static anchor immutability: Verified on every adaptive step (`verify_static_anchor_immutable`, zero weight mutation of `theta_0`).
  - Identical single-optimizer step: `L_total = L_SUTA + 0.20 * L_KL + 0.015 * L_anchor` via `suta_adapt_joint_step`.

### 1.3 Frozen Held-Out Results (`full_gpu_v1`, 3 Seeds, `944` Unseen EDACC Clips)

| Arm | Mean WER ± Std (`Min..Max`) | Mean Per-Seed Disparity ± Std | `ExpL2` (Obs) | `OuterCircle` (Worst) | `UK_British` (Best) | `US_Main` (Obs) | Windows Accepted | Drift $L_2$ Range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Static Baseline** | `55.39% ± 0.00%` (`55.39..55.39%`) | `7.80% ± 0.00%` | `56.31%` | `59.94%` | `52.13%` | `53.59%` | `—` | `0.0000` |
| **Ungated SUTA** | `58.27% ± 0.74%` (`57.43..58.82%`) | `6.06% ± 1.38%` | `60.35%` | `61.27%` | `55.21%` | `56.73%` | `8/8 × 3` | `1.7445–1.7984` |
| **UA-SUTA (No Gate)** | `55.94% ± 0.09%` (`55.88..56.04%`) | `7.53% ± 0.27%` | `57.19%` | `60.15%` | `52.62%` | `54.24%` | `8/8 × 3` | `0.3772–0.3865` |
| **UA-DSG-CTTA (Full)** | `55.48% ± 0.03%` (`55.44..55.50%`) | `7.51% ± 0.16%` | `56.22%` | `59.95%` | `52.44%` | `53.66%` | `2/8, 1/8, 1/8` (`4/24`) | `0.0201–0.0532` |

- **Per-Seed Final Breakdown:**
  - Seed 42: Static `55.39%` (`135.8s`) | Ungated `57.43%`, disp `6.88%`, drift `1.7967` (`901.6s`) | UA-SUTA `55.88%`, disp `7.22%`, drift `0.3865` (`771.8s`) | UA-DSG `55.50%`, disp `7.43%`, drift `0.0407`, acc `[3, 6]` (`773.6s`).
  - Seed 101: Ungated `58.56%`, disp `6.83%`, drift `1.7984` (`905.1s`) | UA-SUTA `56.04%`, disp `7.73%`, drift `0.3792` (`771.3s`) | UA-DSG `55.44%`, disp `7.70%`, drift `0.0201`, acc `[5]` (`778.1s`).
  - Seed 202: Ungated `58.82%`, disp `4.46%` | UA-SUTA `55.90%`, disp `7.65%` | UA-DSG `55.48%`, disp `7.41%`, drift `0.0532`, acc `[2]` (`784.6s`).
- **Acoustic Stress (`720` clips, 6 phases, evaluated on Unseen EDACC Held-Out Test):**
  - `Ungated SUTA` (`6/6` acc, `356.2s`): `55.50% (W1) -> 55.90% -> 56.11% -> 56.42% -> 56.55% -> 56.83% (W6)`, `Drift = 0.9759`, `dWER vs Static = +1.45%` (95% conv CI `[+1.07, +1.83]%`).
  - `UA-SUTA (No Gate)` (`6/6` acc, `313.2s`): `56.34%`, `Drift = 0.1792`, `dWER vs Static = +0.95%` (CI `[+0.72, +1.19]%`).
  - `UA-DSG-CTTA` (`2/6` acc [`W2, W3`]; rejects `W1, W4, W5, W6`, `312.4s`): `55.67%`, `Drift = 0.0368`, `dWER vs Static = +0.28%` (CI `[+0.19, +0.38]%`).
- **Supplementary Runs (`suite_summary.json`, Static ASR only):**
  - `westbrook/English_Accent_DataSet`: `vctk` (`250c / 17s`) **`7.24%`**, `voxpopuli` (`100c / 62s`) **`29.79%`**, `edacc` (`92c / 23s`) **`51.54%`**.
  - `ylacombe/english_dialects` (`390c / 50s`): pooled **`21.56%`** (`disparity 14.11%`; `irish_male 30.69%`, `scottish_male 20.98%`, `northern_female 19.94%`, `scottish_female 19.10%`, `southern_female 16.58%`).

---

## 2. Numerical Inconsistencies & Estimand Audit (Task 1)

### 2.1 Reconciliation of `+1.45 pp` vs `+0.59 pp` (`UA-DSG-CTTA` vs `Ungated SUTA` Disparity)
The apparent contradiction between `+1.45 pp` (`7.51% - 6.06%`) in the summary table and `+0.59 pp` (`[-2.67, +3.23]%`) in the paired bootstrap table is **not a coding crash or missing seed**—it reflects **two distinct statistical quantities combined with asymmetric finite-sample Jensen bias in a non-linear `max - min` estimator**.

Exact field tracing across [`runner.py:685-729`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/runner.py#L685-L729) (`compute_multi_seed_aggregate`) and [`metrics.py:480-508`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/metrics.py#L480-L508) (`summarize_paired_contrast`):

1. **Estimand 1 — Mean of 3 Seed-Specific Disparities (`runner.py:696`):**
   $$\widehat{D}_{\text{seed-mean}}(k) = \frac{1}{3}\sum_{s \in \{42,101,202\}} \left(\max_g \text{WER}_{k,s,g} - \min_g \text{WER}_{k,s,g}\right)$$
   - `Static`: `mean([7.8043, 7.8043, 7.8043]) = 7.8043%`
   - `Ungated SUTA`: `mean([6.8840, 6.8319, 4.4627]) = 6.0595%`
   - `UA-SUTA (No Gate)`: `mean([7.2209, 7.7273, 7.6465]) = 7.5316%`
   - `UA-DSG-CTTA`: `mean([7.4331, 7.6982, 7.4105]) = 7.5139%`
   - **Difference (`UA-DSG - Ungated SUTA`):** **`+1.4544 pp` (`+1.45 pp`)**.

2. **Estimand 2 — Disparity of Pooled-3-Seed / Seed-Averaged Word Counts (`runner.py:706-719`):**
   `avg_frames[k]` averages `(subs + dels + ins)` per clip across `[42, 101, 202]` (`ref_words` identical per clip). Evaluating `compute_disparity` directly on those pooled counts yields:
   - `Static`: `59.9390% - 52.1347% = 7.8043%`
   - `Ungated SUTA`: `61.2703% - 55.2108% = 6.0595%`
   - `UA-SUTA (No Gate)`: `60.1524% - 52.6209% = 7.5316%`
   - `UA-DSG-CTTA`: `59.9492% - 52.4353% = 7.5139%`
   - Because `worst_stratum = OuterCircle_English` and `best_stratum = UK_British_Isles` never switch identities across the 3 individual seeds for any of the 4 arms, Estimand 1 and Estimand 2 are **mathematically identical to 4 decimal places (`+1.4544 pp`)** here. (If worst/best strata ever switched between seeds, Estimand 1 $\ge$ Estimand 2 by Jensen's inequality.)

3. **Estimand 3 — Bootstrap Expectation `boot_mean` (`metrics.py:480-486`, `486-508`):**
   `summarize_paired_contrast` computes `"boot_mean": float(np.nanmean(arr))` over `B = 5,000` bootstrap replicates $\Delta D^{*(b)} = D^*_{\text{UA-DSG}} - D^*_{\text{Ungated}}$ and **never computes or stores the observed sample difference (`+1.4544 pp`)**. Verified across all `5,000` bootstrap draws on `avg_frames`:

| Arm | Observed Point Disparity | Bootstrap Mean Disparity | Jensen Bias ($E^*[D^*] - D_{\text{obs}}$) | `OuterCircle` is Worst (`argmax` / `5,000`) | `ExpL2` is Worst (`argmax` / `5,000`) |
|---|---:|---:|---:|---:|---:|
| **Static** | `7.8043%` | `11.8072%` | **`+4.0029 pp`** | `3,088` (`61.8%`) | `1,255` (`25.1%`) |
| **Ungated SUTA** | `6.0595%` | `10.9085%` | **`+4.8490 pp`** | `2,525` (`50.5%`) | `1,928` (`38.6%`) |
| **UA-SUTA (No Gate)** | `7.5316%` | `11.5725%` | **`+4.0409 pp`** | `2,969` (`59.4%`) | `1,452` (`29.0%`) |
| **UA-DSG-CTTA** | `7.5139%` | `11.4973%` | **`+3.9834 pp`** | `3,111` (`62.2%`) | `1,219` (`24.4%`) |

   **Why `+1.4544 pp` shrinks to `+0.5888 pp`:**
   - Because $D(\mathbf{W}) = \max_g W_g - \min_g W_g$ is convex in $\mathbf{W}$ (difference of convex `max` and concave `min`) and conversation block counts are small (`8, 5, 4, 4`), resampling noise inflates $E^*[\max_g W_g^*]$ upward and $E^*[\min_g W_g^*]$ downward in every arm (`~+4.0 pp` baseline upward bias).
   - Under `Ungated SUTA`, `ExpandingCircle_L2` deteriorates heavily (`56.31% -> 60.35%`), closing to within `0.92 pp` of `OuterCircle_English` (`61.27%`). Consequently, `ExpandingCircle_L2` captures the `argmax` in `1,928/5,000` (`38.6%`) bootstrap draws versus `1,219/5,000` (`24.4%`) in `UA-DSG`, injecting an **extra `+0.8656 pp`** of finite-sample upward Jensen inflation into `Ungated SUTA` (`+4.8490 pp` vs `+3.9834 pp`). Subtracting gives `11.4973% - 10.9085% = +0.5888 pp` (`+0.59%`) even though the true observed sample difference is **`+1.4544 pp` (`+1.45 pp`)**.
   - Even worse, **using raw bootstrap percentiles `[CI_low, CI_high] = [-2.67, +3.23]%` centered around `boot_mean = +0.59 pp` shifts the interval ~`0.87 pp` below the observed estimate `+1.45 pp`** unless bias-corrected (BCa / centered basic bootstrap) or explicitly reported alongside fixed-identity `OuterCircle - UK_British` contrasts.

### 2.2 Additional Numerical Discrepancies Uncovered
1. **`FINAL_PROJECT_REPORT.md` Stress Contrast Mismatch (Severity: Medium):** [`FINAL_PROJECT_REPORT.md:149`](file:///d:/dsg%20%20cta%20projet%20ctta/FINAL_PROJECT_REPORT.md#L149) states `Ungated SUTA` acoustic stress regression is `(+1.51% vs Static [+0.81, +2.38]%)`. In [`results/full_gpu_v1/suite_summary.json`](file:///d:/dsg%20%20cta%20projet%20ctta/results/full_gpu_v1/suite_summary.json), the frozen values under `acoustic_stress.contrasts_vs_static.ungated_suta.overall_wer_diff` are **`+1.45%` (`+0.01446`, 95% conv CI `[+1.07, +1.83]%`, `p = 1.000`)** and speaker-sensitivity **`+1.45%` (`+0.01445`, CI `[+0.95, +1.96]%`)**, matching observed `56.8284% - 55.3888% = +1.4396 pp`. The `+1.51% [+0.81, +2.38]%` text in `FINAL_PROJECT_REPORT.md` does not match any `full_gpu_v1` JSON contrast and must be corrected before citing.
2. **Bootstrap Mean Reported as Stratum Contrast (`FINAL_PROJECT_REPORT.md:145`):** Per-stratum improvements for `UA-DSG vs Ungated SUTA` (`-4.12 pp`, `-1.40 pp`, `-2.58 pp`, `-3.01 pp`) quote `boot_mean` rather than the observed pooled-count differences (**`-4.13 pp`, `-1.32 pp`, `-2.78 pp`, `-3.06 pp`**). A research paper must pick one primary estimand (observed pooled difference with fixed identities, paired with BCa/centered CIs) and report `boot_mean` distortion transparently.
3. **`cpu_pilot_v1` vs `full_gpu_v1` Direction Flip:** In `cpu_pilot_v1` (`160` Canary / `200` Held-Out, `4 × 80` stream clips), `Ungated SUTA` slightly improved WER (`52.68% -> 51.76%`), whereas in `full_gpu_v1` (`775` Canary / `944` Held-Out, `8 × 400` stream clips), `Ungated SUTA` collapsed (`55.39% -> 58.27%`). This confirms `cpu_pilot_v1` stream length (`320` clips) was too short to surface cumulative collapse—reinforcing why pilot outputs must stay non-headline exploratory diagnostics.

---

## 3. Statistical Validity Issues (Tasks 2 & 3)

### 3.1 Gate Multiplicity, Missing Bounds & Sequential Reuse (`dsg.py`, Task 2)
[`src/ua_dsg_ctta/dsg.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/dsg.py) defines `DsgConfig.num_hypotheses = 2 + 2 * n_strata + 1 = 11` ($K = 4$), testing at $\alpha_{\text{adj}} = 0.05 / 11 = 0.004545$ (`99.5455%` one-sided UCB). Direct code and gate-log auditing exposes four statistical issues:

1. **Hypotheses Tested Outside `m = 11` (and Without UCBs):**
   [`evaluate_dsg_gate`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/dsg.py) enforces `pass_a` (`1`), `pass_b` (`1`), `pass_c_live` ($4$), `pass_c_static` ($4$), `pass_d` (`1`) — matching `m = 11` — PLUS **`pass_worst`** (live & static `<= +0.006`) and **`pass_best`** (live & static `<= +0.005`), which are **not counted in `m`** (true test count is at least `13`–`15`, or `11` UCBs + `14` simultaneous point gates) and have **no UCB check**.
   - *Verified empirical consequence:* `evaluate_dsg_gate` logs `ucb_worst_live` and `ucb_best_live`, yet does not gate on them. On **Seed 42 W6 (`ACCEPT`)**, `ucb_best_live = +0.00580 > 0.005`. On **Seed 202 W2 (`ACCEPT`)**, **`ucb_best_live = +0.00557 > 0.005`** violated the `0.50 pp` best-group threshold at the adjusted percentile (`ucb_worst_live = +0.00581` also reached `0.581 pp`, just below the `0.60 pp` cap), yet both updates were committed because `pass_best` inspected only the point difference.
2. **Repeated Sequential Lookups on Fixed Canary Data (`24` Looks Uncorrected):**
   Across `8` sequential windows × `3` seeds, the gate tests the **same `20` Canary conversations (`775` clips)** **`24` times** (`8` correlated looks per continual trajectory). Within-window Bonferroni (`m = 11`) controls Type-I acceptance error for **one standalone window** only; it does not control family-wise or cumulative sequential false-acceptance probability over `8` dependent steps on static Canary data.
   - *Why naive uniform window Bonferroni fails here:* Multiplying `11 × 8 = 88` gives $\alpha_{\text{step}} = 0.000568$ (`99.9432%` UCB). With `n_bootstrap = 5,000`, the upper tail contains only **`2.84` bootstrap draws**, making quantile estimation numerically unstable (`max` order statistic dominates).
   - *Principled fix (for future runs without changing current frozen results):* Replace fixed per-window Bonferroni with an explicit **predeclared sequential alpha-spending plan** across the $W=8$ trajectory—either (a) **Pocock-like geometric $\alpha$-spending** ($\alpha_w = \alpha_{\text{seq}}/W$ paired with **$B \ge 25,000$** bootstrap draws so `99.94%` quantiles retain $\ge 15$ tail draws), (b) **$\alpha$-investing / O'Brien-Fleming spending** (stricter early windows to avoid corrupting step 1, slight recovery after verified safe steps), or (c) **rotating / stratified sub-sampled Canary folds** where non-overlapping Canary folds evaluate sequential windows so looks are not fully correlated on identical clips.
3. **Asymmetric One-Sided Gate Structure (`pt <= 0` Filter):**
   Because `EventA`, `EventB`, and `EventD` all require `point_diff <= 0.0`, acceptance demands nominal point improvement on Canary WER and disparity even when no parameter update actually improves EDACC overall. On all `4/24` accepted main windows (`S42 W3, W6`; `S101 W5`; `S202 W2`), Canary showed slight negative point noise (`-0.027` to `-0.118 pp`), while **all `4` had `ucb_a > 0` and `ucb_b > 0` (`+0.00044` to `+0.00224`)** (never statistical superiority $< 0$), and **every single one regressed slightly on unseen Held-Out Test (`+0.023` to `+0.091 pp`)**:
   - Seed 42 W3: Canary `-0.063 pp` (`ACCEPT`) $\rightarrow$ Held-Out `+0.091 pp`.
   - Seed 42 W6: Canary `-0.027 pp` (`ACCEPT`) $\rightarrow$ Held-Out `+0.023 pp`.
   - Seed 101 W5: Canary `-0.091 pp` (`ACCEPT`) $\rightarrow$ Held-Out `+0.053 pp`.
   - Seed 202 W2: Canary `-0.118 pp` (`ACCEPT`) $\rightarrow$ Held-Out `+0.091 pp`.
   *(Note also that `runner.py` discards pre-rollback Held-Out predictions on rejected windows, preventing direct retrospective precision/recall calculation of Canary gate accuracy on the `20` rejected windows.)*

### 3.2 Conversation Bootstrap, Mixed-Stratum Dyads & Cluster Power (`metrics.py`, Task 3)
[`paired_conversation_cluster_bootstrap`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/metrics.py#L271-L390) preserves whole EDACC dyads atomically (`sum` of `(error, ref_words)` per `(conv_id, stratum)` cell kept intact), uses identical resampled `conv_ids` across all arms per replicate, and **correctly aggregates errors across the 3 seeds per fixed clip before bootstrapping (`avg_frames`) so `3` seeds do not falsely inflate `N_conv = 21` to `63`**.

However, two subtle structural issues require transparent disclosure and sensitivity validation:

1. **Rarest-Stratum Block Assignment on Mixed-Stratum Dyads:**
   `9/20` Canary conversations and **`7/21` Held-Out conversations** contain two speakers from *different* strata (`EDACC-C03, C14, C17, C20, C34, C42, C64`). To stratify resampling without splitting dyads, `metrics.py` assigns each mixed conversation solely to its rarest appearing stratum:
   - `UK_British_Isles` (4 convs): `C03` (`UK+US`), `C17` (`UK+US`), `C42` (`ExpL2+UK`), `C46` (`UK+UK`).
   - `US_Mainstream` (4 convs): `C14` (`ExpL2+US`), `C20` (`ExpL2+US`), `C31` (`US+US`), `C64` (`ExpL2+US`).
   - `OuterCircle_English` (5 convs): `C34` (`Outer+US`), `C35, C43, C48, C52`.
   - `ExpandingCircle_L2` (8 convs): `C13, C18, C30, C38, C40, C57, C59, C60`.
   *Side effect:* `3` of the `7` `US_Mainstream` conversations (`C03, C17, C34`) are sampled inside `UK` or `Outer` blocks rather than the `US` block, altering the joint correlation structure of `US_Mainstream` vs pure independent strata, and inflating/distorting variance ratios slightly across strata.
2. **Counterfactual Sensitivity Check (Verified Empirically, `B = 5,000`):**
   We ran an unstratified whole-conversation cluster bootstrap (`rng.integers(0, 21, size=(5000, 21))`) directly on `avg_frames` (preserving mixed dyad speaker-stratum counts cleanly without rarest-block distortion; `67/5,000` [`1.34%`] draws dropped $\ge 1$ rare stratum). Results match closely:
   - **`UA-DSG vs Static`:** Current Stratified `+0.09% [-0.05, +0.21]% (p=0.8948)` | Unstratified `+0.08% [-0.09, +0.22]% (p=0.8482)` | Disparity `-0.31% [-0.70, +0.16]%` vs `-0.33% [-0.76, +0.16]%`.
   - **`UA-DSG vs Ungated SUTA`:** Current Stratified `-2.79% [-3.41, -2.20]% (p<0.001)` | Unstratified `-2.79% [-3.48, -2.06]% (p<0.001)` | Disparity `+0.59% [-2.67, +3.23]%` vs `+0.70% [-2.67, +3.56]%`.
   - **`UA-DSG vs UA-SUTA (No Gate)`:** Current Stratified `-0.46% [-0.77, -0.14]% (p=0.0028)` | Unstratified `-0.46% [-0.81, -0.14]% (p=0.0014)` | Disparity `-0.08% [-1.51, +1.02]%` vs `+0.01% [-1.62, +1.40]%`.
   *Takeaway:* Core overall WER and stability conclusions are **robust** to the rarest-stratum block heuristic, though per-stratum certainty for `UK_British_Isles` (`4` blocks, `5` speakers) and `US_Mainstream` (`4` blocks, `8` speakers) remains inherently limited by $N \le 5$ clusters. An ideal paper implementation would preserve true multi-stratum membership via **unstratified rejection/post-stratified whole-conversation bootstrap** (discarding/re-drawing the `~1.3%` empty-stratum draws or computing BCa intervals) as primary alongside speaker-cluster sensitivity.

---

## 4. Canary Supervision & Deployment Assumptions (Task 4)

Tracing every tensor and CSV entering [`run_adaptive_arm`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/runner.py#L457-L650) and [`evaluate_dsg_gate`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/dsg.py):

1. **Where Transcripts Are Used vs Withheld:**
   - **Adaptation (`suta_adapt_batch`, `suta_adapt_joint_step`):** Receives **audio waveforms only** from CV27 (`stream_has_ref_column = 0`). Verified in `build_unlabelled_stream_manifest` and `suite_summary.json`. Reference transcripts never enter gradient updates.
   - **Safety Decision (`evaluate_model_on_clips` inside DSG):** Uses ground-truth human transcripts on the **`775`-clip Canary Sentinel (`20` EDACC conversations)** every window to compute exact `subs`, `dels`, `ins`, per-stratum WER, disparity, and bootstrap UCBs.
   - **Exact Classification:** UA-DSG-CTTA is **unlabelled test-time adaptation paired with supervised Canary safety gating** (analogous to production canary shadow-testing with a curated gold evaluation set). Claiming "completely label-free" or "end-to-end unsupervised CTTA" is factually false and would result in desk/reviewer rejection.
2. **Threshold Selection Provenance:**
   Git history (`813fd8b`, Dec 25 2026) confirms `configs/experiment.yaml` hyperparameters (`tau_low=0.050`, `tau_high=0.45`, `tau_kl=0.050`, `tau_blank=0.85`, `max_frame_entropy=0.55`, `anchor_weight=0.015`, `kl_weight=0.20`, DSG margins `0.015`/`0.006`/`0.005`/`0.035`) were fixed in YAML prior to executing `cpu_pilot_v1` and remained untouched in `full_gpu_v1` (except adding `cluster_unit: "conversation"` in `fc4fa3b`). While Held-Out Test was never tuned against, the DSG margins and SUTA cutoffs were tuned informally during pre-`813fd8b` development (which used the old exposed `sentinel_refs.csv`) and not via an explicitly logged independent EDACC dev split (there were none left after partitioning `41` convs into `20 + 21`).
3. **Deployment Realism & Canary Reuse Risks:**
   - Maintaining `775` human-transcribed, accent-labeled, conversation-disjoint clips represents roughly `~1.0–1.5 hours` of annotated audio—realistic as an operational QA regression suite, provided: (a) Canary transcripts are representative of target deployment acoustics, (b) Canary is periodically refreshed/rotated so greedy point-improvement selection (`pt <= 0`) cannot overfit Canary noise (`4/24` Canary accepts $\rightarrow$ `4/4` minor Held-Out regressions already shows weak Canary overfitting), and (c) annotation cost is reported quantitatively.

---

## 5. Cross-Corpus vs Target-Domain Test-Time Adaptation (Task 5)

Tracing audio provenance end-to-end in [`configs/experiment.yaml`](file:///d:/dsg%20%20cta%20projet%20ctta/configs/experiment.yaml) and [`data.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/data.py):

- **Actual Audio Flow in `full_gpu_v1`:**
  $$\text{Common Voice 27 Unexposed Pool (3,200 read/monologue `.mp3` clips/seed)} \xrightarrow{\text{Unsupervised SUTA/UA-SUTA}} \theta' \xrightarrow{\text{Supervised EDACC Canary (775 clips)}} \text{Accept/Reject} \xrightarrow{\text{Eval}} \text{EDACC Held-Out (944 dyadic clips)}$$
- **Why This Is Cross-Corpus Adaptation (Not Conventional Target-Domain TTA):**
  Conventional CTTA adapts on unlabelled utterances arriving from the **same target domain / acoustic distribution** (e.g., an incoming stream of unlabelled spontaneous EDACC conversations) and evaluates on held-out/subsequent utterances of that same domain. Here, CV27 consists primarily of **short read prompts recorded individually on consumer microphones**, whereas EDACC consists of **long, informal, noisy, spontaneous dyadic Zoom/telephony conversations with overlaps, hesitations (`uh/um`), and conversational turn-taking**.
- **Consequence Visible in the Data:**
  1. Entropy minimization gradients computed on read CV27 sentences do not generalize to spontaneous conversational EDACC recognition (`UA-SUTA (No Gate)` degrades WER from `55.39%` to `55.94%`, `95% CI [+0.18, +0.92]%`, `99.7%` bootstrap probability of worsening / `p_one_sided_worse = 0.997`).
  2. Consequently, DSG cannot discover beneficial adaptation windows (`20/24` rejected; LR quickly drops to `1e-5`), leaving `UA-DSG-CTTA` acting mostly as a "do-no-harm" circuit breaker rather than improving target accuracy over Static.
- **How to Fix Framing vs New Experiment Requirements:**
  - **Option A (Reframe Existing Setup Honestly — Lowest Cost):** Title and position the paper explicitly around **Cross-Corpus Continual Adaptation with Canary-Supervised Safety Gating**—studying how safety gating prevents catastrophic cross-corpus transfer collapse when stream data mismatch deployment data. (Still requires adding DSUTA/DMSUTA baselines and stress/adapted supplementary arms.)
  - **Option B (True In-Domain Target-Domain CTTA — Strongly Preferred for Interspeech/ICASSP):** Because `edinburghcstr/edacc` has `41` eligible conversations—already 100% consumed by `20 Canary + 21 Held-Out`—**there are zero remaining EDACC conversations** to build an unlabelled EDACC adaptation stream. Pursuing true target-domain conversational CTTA requires acquiring a **second independent multi-accent spontaneous/conversational corpus** (or redistributing conversations across 3 disjoint sets inside a larger corpus / pooling clean splits of another conversational corpus like **Switchboard + L2-ARCTIC** or **VoxCeleb/SpeechAccent/CORSIC/CORAAL**, strictly without mixing corpora into one WER):
    - **Stream (Unlabelled target domain):** $\ge 15\text{–}30$ conversations / $\ge 1,500\text{–}3,000$ clips, speaker/conversation-disjoint.
    - **Canary Sentinel (Labelled target domain):** $\ge 15\text{–}20$ conversations (`>= 4` per stratum).
    - **Held-Out Test (Labelled target domain):** $\ge 25\text{–}40$ conversations (`>= 8`–`10` per stratum to yield adequate statistical power and narrow stratum CIs).

---

## 6. Benchmark & Evaluation Concerns (Task 6)

Auditing [`clean_edacc_reference` & `build_edacc_partitions`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/data.py), [`normalize_text` & `compute_word_edit_counts`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/metrics.py), and [`seed_42/static_test.csv`](file:///d:/dsg%20%20cta%20projet%20ctta/results/full_gpu_v1/seed_42/static_test.csv) explains **why our Static WER (`55.39%`) differs substantially from the official EDACC paper benchmark (`19.7%` reported by Sanabria et al., ICASSP 2023 / arXiv:2303.18110)**—and flags two protocol nuances to document:

1. **Backbone Model Capacity & Pretraining mismatch (Primary Cause, ~25–35 pp gap):**
   - `19.7%` in the official EDACC paper comes from large multilingual/weakly supervised encoder-decoder models (such as **Whisper Large-v2** / large E2E models trained on hundreds of thousands of hours of diverse conversational, accented, and noisy audio).
   - Our backbone is **`facebook/wav2vec2-base-960h`** (`95M` params, pretrained/CTC-finetuned solely on **960 hours of clean read LibriSpeech audiobooks**), evaluated with **zero language model (`greedy argmax CTC decoding`)**. Zero-shot LibriSpeech-trained Wav2Vec2-Base with greedy CTC is widely known to lose accuracy sharply on spontaneous telephony speech, non-US accents, overlaps, and conversational disfluencies.
2. **EDACC Segmentation, Val+Test Remixing & Sub-sampling Differences:**
   - Official HF `edinburghcstr/edacc` separates `validation` and `test` splits cleanly; our protocol pools both splits (`19,137` rows), excludes `18` exposed + `2` unknown-accent conversations, excludes `"IGNORE"`/tag rows (`clean_edacc_reference`), filters strictly to `word_count >= 3` and `1.2s <= dur <= 12.0s` (`Held-Out: mean 4.976s, mean 13.91 words`), and speaker-balances subsamples to **`944` clips** (mixing `485` HF `test` + `459` HF `validation` clips). Official `sclite`/`.stm` evaluation over the unpruned full `test` split is therefore **not numerically comparable** to our `944`-clip `55.39%` figure.
3. **Text Normalization & Disfluency Sensitivity (Verified Directly):**
   - Total Held-Out static error breakdown (`seed_42/static_test.csv`): `13,129` reference words, `11,944` hypothesis words, `S = 5,279`, `D = 1,589`, `I = 404` $\rightarrow$ `7,272 / 13,129 = 55.3888%` (`0/944` empty hypotheses).
   - `normalize_text()` retains lowercase apostrophe contractions (`'` exists in Wav2Vec2's 32-token vocab; `428/944` Held-Out clips contain `'`, yielding `57.25%` mean clip WER vs `63.25%` without `'`) and keeps conversational fillers (`uh`, `um`, `mm`, `hm`, `er`, `ah`, `oh`, `yeah` appear in `486/944` clips) and false starts (e.g., `REF="rea reading and" | HYP="reading and"`).
   - **Code quirk uncovered in `normalize_text()`:** Stripping `<...>` and `[...]` brackets works, whereas `((unintelligible))` strips parentheses while retaining `"unintelligible"` (`normalize_text("uh-huh <overlap> [laughter] ((unintelligible))") -> "uh huh unintelligible"`). Though `0/944` held-out clips triggered `<`, `[`, `(`, `IGNORE`, or `-` after `clean_edacc_reference()` pre-filtering, adding explicit `((...))` removal in `normalize_text()` is cleaner for general EDACC scoring.
4. **Latent Config Oversight (`Irish English`):**
   - [`configs/experiment.yaml:18-29`](file:///d:/dsg%20%20cta%20projet%20ctta/configs/experiment.yaml#L18-L29) omits `"Irish English"` from `stratum_map`, causing it to fall back to `ExpandingCircle_L2` rather than `UK_British_Isles` (or a dedicated British Isles/Inner Circle group). In `full_gpu_v1`, all `4` Irish EDACC conversations (`C47, C50, C61, C63`) were already excluded as previously exposed (`edacc_61_conversations_inventory.csv`), so **zero clips were misclassified** in `full_gpu_v1`—but the mapping must be fixed before extending EDACC splits.
5. **Non-`sclite` Custom Levenshtein Scorer:**
   `compute_word_edit_counts` computes standard whitespace-split word Levenshtein (`subs/dels/ins`) via custom Python DP rather than NIST `sclite` with official EDACC `.glm` normalization mappings (e.g., UK/US spelling variants, hesitation normalization, compound forms).

---

## 7. Related-Work Comparison & Novelty Gaps (Task 7)

Below is an evidence-verified comparison of **SUTA**, **DSUTA**, **DMSUTA**, **UA-SUTA (No Gate)**, and **UA-DSG-CTTA**. Items labeled *(Full PDF unverified)* reflect details not exposed in abstracts/summaries retrieved during this audit and must be verified directly from the full papers/repos before final Related Work claims.

| Dimension | **SUTA (Interspeech 2022)** — Lin, Li & Lee | **DSUTA (EMNLP 2024)** — Lin, Huang & Lee (`arXiv:2406.11064`) | **DMSUTA (EMNLP 2025)** — Wang et al. (`2025.emnlp-main.1107`) | **UA-SUTA (No Gate, Ours)** | **UA-DSG-CTTA (Full, Ours)** |
|---|---|---|---|---|---|
| **Setting** | Single-utterance (episodic reset per clip) | Continual stream across non-stationary noise/domains | Continual stream across long-term shifting domains | Cross-corpus / continual window stream | Cross-corpus / continual window stream |
| **Adaptation Objective** | Entropy minimization (`all valid frames`) + MCC | Fast-slow EM adaptation (`SUTA`-based per-utterance + slow meta-params $\phi_t$) | Single-utterance TTA objectives across dynamic checkpoint pool *(exact frame mask/MCC details: PDF unverified)* | Confident-blank-excluded phonetic entropy (`tau_b=0.85, H<0.55`) + dynamic-blank MCC + immutable $\theta_0$ KL & $L_2$ anchors | Same `UA-SUTA` joint objective + selective LayerNorm `0..5` |
| **Drift / Collapse Defense** | Reset weights per utterance (`T=1`) | **Fast-slow separation + dynamic reset** to $\theta_0$ or $\phi_t$ when entropy/shift threshold triggers *(exact shift detector $D_t$ formula: PDF unverified)* | **Dynamic model bank + sample-specific checkpoint subset selection + adaptive ensembling + filtering collapsed checkpoints** *(exact pruning rule: PDF unverified)* | Fixed immutable $\theta_0$ KL & $L_2$ anchor + LR constant (`5e-5`) | Immutable $\theta_0$ anchor + **paired conversation-clustered DSG gate + transactional weight/AdamW rollback + LR backoff** |
| **External Labelled Validation** | **No** (100% label-free) | **No** (100% label-free; *verify exact reset signals in PDF*) | **No** (100% label-free) | **No** (adaptation stream uses zero labels) | **Yes** (`775`-clip labelled Canary Sentinel checked at every window end) |
| **Explicit Group / Disparity Protection** | **No** | **No** | **No** | **No** | **Yes** (worst-stratum, best-stratum non-regression, per-stratum & disparity bounds) |
| **Benchmarked in `full_gpu_v1`?** | Only as continual *ungated* adaptation (`Ungated SUTA`), not episodic reset | **No (Missing Baseline)** | **No (Missing Baseline)** | **Yes** (`55.94%`, `dWER=-2.33pp` vs Ungated) | **Yes** (`55.48%`, `dWER=-0.46pp` vs UA-SUTA, `+0.09pp` vs Static) |

### Genuine Novelty vs Gaps
- **Where genuine novelty exists (if proven against stronger baselines):** Neither DSUTA nor DMSUTA monitors **demographic/accent subgroup regression or levelling-down disparity** (where overall accuracy or disparity looks better only because mainstream groups worsen). Combining blank-filtered phonetic anchoring (`UA-SUTA`), paired **conversation-clustered** statistical safety bounds with best-group non-regression, and exact optimizer/weight rollback (`UA-DSG`) is a legitimate engineering & safety-control contribution—**specifically for deployments that permit a small labelled Canary Sentinel**.
- **Critical Novelty / Experimental Gaps:**
  1. **Missing DSUTA & DMSUTA Baselines (High):** Reviewers at Interspeech/ICASSP will reject claiming stability superiority over "CTTA methods" based solely on defeating naive `Ungated SUTA` (`steps_per_batch=2`, no anchor, no reset). We must also include **episodic SUTA** (single-utterance reset baseline), **DSUTA**, and **DMSUTA** under identical streams, checkpoints, and EDACC partitions.
  2. **Missing Naive Gate Ablation:** Testing `UA-DSG` against a simpler **overall-WER-only gate** (no disparity/stratum/best-group criteria) is necessary to prove that the disparity/best-group rules actually contribute beyond simple Canary WER gating.
  3. **Untested External Generalization:** `westbrook` (`vctk/voxpopuli/edacc`) and `ylacombe/english_dialects` evaluated **Static ASR only** (`suite_summary.json`); none of the adapted checkpoints (`Ungated`, `UA-SUTA`, `UA-DSG`) were tested on them.

---

## 8. Prioritized Additional Real-Data Experiments (Roadmap for Stage 2–4)

Do **not** launch all experiments blindly; execute in strict order after resolving literature internals (full PDF read of DSUTA/DMSUTA):

1. **P0 — Resolve Study Framing (Option A vs Option B) & Fix Protocol Hygiene:**
   - Decide whether to retain Cross-Corpus CV27$\rightarrow$EDACC (**Option A**) or construct a genuine **In-Domain Target Conversational Stream** (**Option B**, requiring a larger multi-accent conversational dataset split into Stream / Canary / Held-Out with $\ge 8\text{–}10$ conversations per stratum and fixed `"Irish English"` config mapping).
   - If using Canary gating longitudinally, pre-specify **sequential $\alpha$-spending** ($B \ge 25,000$) and fix `pass_worst`/`pass_best` to use proper UCB inclusion in $m$, plus add optional counterfactual **pre-rollback held-out logging** (post-run research diagnostic only, never exposed to gate) so Gate Precision / Recall (true safe accepts vs false-safe accepts vs conservative rejects) can be measured directly.
2. **P1 — Add Essential Comparative Baselines on Exact Same Protocol:**
   - **Episodic SUTA (reset per utterance, Interspeech 2022 original formulation)** — crucial to show whether continual adaptation helps/hurts relative to single-utterance reset.
   - **DSUTA (EMNLP 2024)** — fast-slow + unsupervised dynamic reset.
   - **DMSUTA (EMNLP 2025)** — dynamic model bank + sample selection + ensembling.
   - **Overall-WER-only Canary Gate** — isolates whether group-disparity & best-group constraints add protection beyond a simple WER canary.
3. **P2 — Evaluate All Arms on Supplementary Corpora & Acoustic Shifts:**
   - Run all adapted arms (`Static`, `Episodic SUTA`, `DSUTA`, `DMSUTA`, `UA-SUTA`, `UA-DSG`) on `westbrook` (strictly per-corpus `vctk`, `voxpopuli`, `edacc`) and `ylacombe/english_dialects`, plus expanded multi-order **acoustic stress sequences** (varying SNR severities and returning to clean conversational audio) where target adaptation actually has room to recover.
4. **P3 — Targeted Component Ablations & Formal Non-Inferiority Analysis:**
   - Run focused real-data ablations isolating: blank-frame mask (`tau_blank`), static KL vs $L_2$ anchor, sequential $\alpha$-spending vs per-window Bonferroni, and best-group protection (`margin_best_point`) during cross-corpus and acoustic-stress runs.
   - Pre-register a **non-inferiority margin** $\Delta_{\text{NI}}$ (e.g., $\le +0.50\text{ pp}$ vs Static, fixed *before* new runs) and expand adaptation seeds ($5\text{–}10$ seeds) alongside a larger independent conversation test set (`>= 40` convs) or stronger backbone validation (e.g., `wav2vec2-large-960h` or Whisper-CTC/encoder-decoder compatibility check).

---

## 9. Claims That Can Safely Appear in a Research Paper Today

Grounded strictly in verified `full_gpu_v1` outputs:
1. *"Under cross-corpus continual adaptation from Common Voice 27 read speech to spontaneous EDACC dyadic conversations (`facebook/wav2vec2-base-960h`, 3 stream seeds × 3,200 clips), naive continual adaptation (`Ungated SUTA`) suffers significant parameter drift (`1.74–1.80` $L_2$) and worsens unseen EDACC held-out WER by **`+2.88 pp`** (`55.39% -> 58.27%`, 95% conversation-clustered CI `[+2.20, +3.55]%`, `p = 1.000` for worsening)."*
2. *"Ungated SUTA's apparent reduction in observed max–min stratum disparity (`7.80% -> 6.06%`, `-1.74 pp`) is a **levelling-down artifact**: every single stratum deteriorates, including the worst group (`OuterCircle_English`: `59.94% -> 61.27%`), while the best group deteriorates faster (`UK_British_Isles`: `52.13% -> 55.21%`, `+3.08 pp`)."*
3. *"Confident CTC blank exclusion (`tau_blank = 0.85`), selective entropy framing (`0.050–0.45`), layer restriction (`0..5`), and immutable static anchoring (`UA-SUTA`, no gate) eliminate ~81% of continual degradation relative to Ungated SUTA (`58.27% -> 55.94%`), reducing drift by ~78% (`0.38` $L_2$)."*
4. *"Adding conversation-clustered Canary DSG safety gating with best-group non-regression bounds and transactional AdamW/weight rollback (`UA-DSG-CTTA`) yields a further **`-0.46 pp`** held-out WER reduction over `UA-SUTA` (95% conv CI `[-0.77, -0.14]%`, `p = 0.003`; speaker-clustered sensitivity `p = 0.005`) and **`-2.79 pp`** over `Ungated SUTA` (`[-3.41, -2.20]%`, `p < 0.001`), capping weight drift at `0.020–0.053` across 8 windows."*
5. *"Under a 6-phase non-stationary acoustic stress stream (`720` clips), `UA-DSG-CTTA` rejects severe-noise/reverberation drift (`W4–W6`) and keeps final EDACC WER at `55.67%` vs `56.83%` (`Ungated SUTA`, `+1.45%` vs Static CI `[+1.07, +1.83]%`) and `56.34%` (`UA-SUTA`, `+0.95%` vs Static)."*
6. *"Pooling diverse English corpora (`VCTK 7.24%`, `VoxPopuli 29.79%`, `EDACC 51.54%`) under unified accent metrics conflates >44 percentage points of recording-domain shift with speaker accent differences."*
7. *"Our proposed controller represents **unlabelled continual stream adaptation combined with supervised Canary safety validation**, not end-to-end label-free TTA."*

---

## 10. Claims That Must NOT Yet Be Made

1. **DO NOT claim UA-DSG-CTTA improves ASR accuracy over the frozen Static model:** Observed effect is `+0.09 pp` (`55.48%` vs `55.39%`, 95% conv CI `[-0.05, +0.21]%`, `p = 0.895`), and all `4/24` accepted updates regressed slightly (`+0.023` to `+0.091 pp`) on Held-Out Test.
2. **DO NOT claim superiority over state-of-the-art CTTA methods (`DSUTA`, `DMSUTA`, or episodic `SUTA`):** None of those three baselines were evaluated in `cpu_pilot_v1` or `full_gpu_v1`.
3. **DO NOT claim completely unsupervised or label-free operation:** `DSG` consumes human ground-truth transcripts on `775` Canary Sentinel clips (`20` conversations) at every window boundary.
4. **DO NOT describe `full_gpu_v1` as conventional target-domain test-time adaptation without qualifying the cross-corpus split:** Adaptation audio (`CV27`) and evaluation audio (`EDACC`) come from structurally distinct corpora and speaking styles.
5. **DO NOT cite `+0.59 pp` as the observed disparity difference against `Ungated SUTA` without explaining the `+1.45 pp` point discrepancy:** Explicitly distinguish the observed difference (`+1.45 pp`) from the asymmetrically Jensen-inflated paired bootstrap mean (`+0.59 pp`).
6. **DO NOT claim exact family-wise Type-I error control ($\alpha = 0.05$) across the sequential CTTA run:** `pass_worst`/`pass_best` sit outside `m = 11` as point-only checks (`2/4` accepted windows had `ucb_best_live > 0.005`), and `8` sequential Canary looks are uncorrected across windows.
7. **DO NOT claim strong statistical power within individual UK/US strata or claim "accent fairness solved":** `UK_British_Isles` and `US_Mainstream` rely on `4` conversation blocks each (`5` and `8` speakers across `7` mixed-stratum dyads), and the four EDACC strata are coarse analytical groupings rather than homogeneous accents.
8. **DO NOT claim adapted generalization to `westbrook` or `ylacombe/english_dialects`:** Only `Static Wav2Vec2` was run on those supplementary datasets.
9. **DO NOT quote `+1.51% [+0.81, +2.38]%` for `Ungated SUTA` acoustic stress regression (currently in `FINAL_PROJECT_REPORT.md:149`):** Frozen `suite_summary.json` records `+1.45% [+1.07, +1.83]%` (`56.83%` vs `55.39%`).
