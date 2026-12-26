# v2 Research Protocol Specification & Pre-Registered Lock (`v2_research`)

**Status:** **LOCKED SPECIFICATION — PRE-IMPLEMENTATION, READ-ONLY.**  
**Working Paper Title:** *Canary-Supervised Safety Gating for Cross-Corpus Continual Adaptation in Accent-Variable ASR*  
**Primary Objective:** Evaluate whether Canary-supervised statistical gating and phonetic-masked static anchoring prevent harmful continual adaptation regressions during cross-corpus ASR adaptation (`Common Voice 27 -> EDACC` and non-stationary acoustic stress), compared fairly against faithful reproductions of **Episodic SUTA**, **CSUTA**, **DSUTA**, **AWMC**, and **DMSUTA**, plus sealed external generalization inference on **AppTek Call-Center Dialogues (`leaderboard_shortform`)**, **Westbrook**, and **English Dialects**.  
**Historical Preservation:** [`results/full_gpu_v1/`](file:///d:/dsg%20%20cta%20projet%20ctta/results/full_gpu_v1/suite_summary.json) and [`results/cpu_pilot_v1/`](file:///d:/dsg%20%20cta%20projet%20ctta/results/cpu_pilot_v1/suite_summary.json) remain permanently frozen and unmodified. In `v2_research` writing, frozen `full_gpu_v1` arms are reclassified accurately:

| Historical `full_gpu_v1` Name | Reclassified Scientific Role in `v2` Publications |
|---|---|
| `Static` | Static pretrained source baseline (`wav2vec2-base-960h`) |
| `Ungated SUTA` *(historical)* | **Frozen legacy project-specific ungated continual adaptation baseline** *(NOT faithful SUTA/CSUTA)* |
| `UA-SUTA (No Gate)` *(historical)* | Project-specific continual adaptation without DSG controller |
| `UA-DSG-CTTA` *(historical)* | Project-specific controlled adaptation (with `v1` un-UCB'd `pass_worst`/`pass_best` & per-window gate) |

---

## 1. Baseline Reproduction Specification (`9` Cross-Corpus Arms + `2` Separate Tier 2 References)

All adaptation runs share the exact same pinned backbone (`facebook/wav2vec2-base-960h`, `blank_id = 0` validated dynamically via [`validate_blank_id`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/models.py), `16 kHz` polyphase resampling, zero-LM greedy CTC decoding, identical initial pre-adaptation `t=0` predictions verified bit-for-bit across frozen-inference arms).

Because prior speech TTA literature spans **two structurally different evaluation regimes**, `v2_research` defines **`8` protocol-matched primary Tier 0/1 cross-corpus arms** plus **`1` historical bridge comparator (`legacy_ungated_continual`)** (`9` comparable zero-test-backprop runs total), and **separately** tracks **2 Tier 2 target-utterance adaptation references (`backprop on each EDACC test clip`)** — never counting Tier 2 inside the cross-corpus arms, and explicitly distinguishing the historical `full_gpu_v1` hyperparameter bridge from newly protocol-matched v2 baselines.

### 1.1 Tier 0 & Tier 1 — Eight Protocol-Matched Primary Arms + One Historical Bridge Comparator (`Zero Test-Clip Backprop at Eval`)

| Arm ID & Label | Role & Provenance | Adaptation Objective & Losses | Updated Params & Optimizer | Continual Reset / Gate Control | Evaluation Inference Mode |
|---|---|---|---|---|---|
| **1. `static`** (`Static Baseline`) | `protocol_matched_v2_primary` · Frozen HF `facebook/wav2vec2-base-960h` | None | `0` trainable (`eval()` mode) | Static ($\theta_0$ immutable) | Standard duration-sorted batched forward (`bs=16`) |
| **2. `legacy_ungated_continual`** (`Legacy Ungated Bridge`) | **`historical_bridge_comparator` (NOT a protocol-matched v2 baseline)** · `full_gpu_v1` `"Ungated SUTA"` re-run cleanly on `v2` seeds (**NOT faithful SUTA/CSUTA**) | $\mathcal{L}_{\text{em}}(\text{all frames, }\tau_b=1.0) + 0.30\,\mathcal{L}_{\text{mcc}}(\text{unweighted, blank excl.})$ at $T=2.0$ | LN layers `0..11` only (`40,448` params); `AdamW`, constant `lr=5e-5`, **`steps=2`/batch (`bs=4`)** | Blank ratio guard (`0.96`) only; accepts `8/8` windows | Evaluate checkpoint $\theta_w$ after window $w$ on Held-Out EDACC (zero test-clip updates) |
| **3. `csuta`** (`Faithful Continual SUTA`) | **Official code alignment:** `ASR-TTA` (`src/system/suta.py`, `suta.yaml`, `1step.yaml`) + Lin et al. (EMNLP 2024 Sec. 4.3) | $0.30\,\mathcal{L}_{\text{em}}(\text{non\_blank}) + 0.70\,\mathcal{L}_{\text{mcc}}(\text{reweight}=1+e^{-H})$, $T=2.5$; masks `argmax != 0` in EM; `div=0, l2=0` | `LayerNorm` + CNN `feature_extractor` + `feature_projection`; `AdamW`, `lr=2e-5`, **`steps=1`/utt** (`bs=1` stream order per DSUTA Sec. 4.3) | None (no resets across 3,200 stream clips) | Evaluate checkpoint $\theta_w$ after window $w$ on Held-Out EDACC (zero test-clip updates) |
| **4. `dsuta_slow`** (`DSUTA Slow Branch`) | **Official code alignment:** `ASR-TTA` (`dsuta_reset.py` `DSUTAResetStrategy` + `DynamicResetSystem`, `dynamic-reset.yaml`, `5step.yaml`) | Same SUTA objective ($0.30\,\mathcal{L}_{\text{em}} + 0.70\,\mathcal{L}_{\text{mcc}}$, `non_blank=True, reweight=True, T=2.5`) | `LayerNorm` + CNN `Feat` + `Proj`; `AdamW`, `lr=2e-5`; slow meta-update every **$M=5$** stream clips via `suta_adapt_auto` ($B=1$ accum) | **Unsupervised LII Z-test reset:** $K=100$ construction ($\phi_{\mathcal{D}} = \phi_{r+\lfloor K/2 \rfloor}$), $Z = \frac{\overline{\text{LII}}_M - \mu}{\sigma/\sqrt{M}} > 2$, patience $P=2$ $\rightarrow \phi_{t+1} \leftarrow \phi_{\text{pre}}$ | Evaluate slow meta-params $\phi_w$ at window $w$ on Held-Out EDACC (**zero test-clip updates**, matches DSUTA Fig. 4 `(5, 0)`) |
| **5. `awmc`** (`AWMC Chaser/Leader`) | **Code reproduction via `ASR-TTA`:** `src/strategies/awmc.py` + `config/system/awmc.yaml` (Lee et al., ASRU 2023 re-impl.) | Dual pseudo-label CTC loss (`anchor_pl_target` + `leader_pl_target` via `ctc_adapt_auto`) | `Chaser` updates **`LayerNorm` + encoder `BitFit` biases** (`train_feature=False`); `AdamW`, `lr=2e-4`, `steps=1`; `Leader` EMA $\alpha=0.999$ task-vector merge | Anchor ($\theta_0$) frozen + EMA Leader ($\theta_{\text{leader}}$) | Primary: evaluate frozen `Chaser` checkpoint at window $w$ (matching `awmc.py:117`); secondary: log `Leader` checkpoint alongside |
| **6. `dmsuta_bank`** (`DMSUTA-Inspired Bank Baseline`) | **DMSUTA-inspired independent reimplementation** of Wang et al. (EMNLP 2025, Alg. 1 & Eq. 1–5; no official author code released; *not claimed identical to unreleased code*) | Per-bank SUTA objective ($\mathcal{L}_{\text{em}} + \mathcal{L}_{\text{cc}}$ matching SUTA `0.30/0.70, non_blank=True, reweight=True, T=2.5`) on selected members $\mathcal{S}(x_t)$ | Bank $\mathcal{F} = \{f_1,\dots,f_6\}$ (`m=6`); `LN+Feat`, `lr=2e-5`, $N=1$ stream step + weight EMA **$\alpha=0.94$** (`Eq. 1`). Selection (`Eq. 2–4`): $\text{Conf}_i \ge \min(0.99, 1.2\,\text{Conf}_0) \land \text{Var}_i \le 6.0\,\text{Var}_0$ across all $n=5$ paper augmentations (volume, time-stretch, time-shift, STFT pitch-shift, waveform distortion) | **Population bank reset (`Eq. 5`):** reset $f_i$ to $\theta_0$ when update count $C(f_i) > 400$ or inactivity $> 200$ (and refresh most-updated if $\mathcal{S}(x_t)=\emptyset$); remaining deviations (unreleased $\epsilon_c/\epsilon_a/\text{Conf}/\text{Var}$ definitions, Sec. 4.2 `2` vs Table 5 `1.2` discrepancy, clean-speech `0.99` saturation cap) documented explicitly | Freeze bank $\mathcal{F}_w$ at window $w$; evaluate `Eq. 2–4` checkpoint subset probability averaging on Held-Out EDACC (**zero test-clip weight updates**) |
| **7. `ua_suta_nogate`** (`UA-SUTA, No Gate`) | Proposed continual objective ablation ([`suta.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/suta.py)) | Phonetic-mask $\mathcal{L}_{\text{em}}$ (`~((pred==0)&p_0>0.85) & H<0.55`) + non-blank-weighted `blank_id`-excluded `0.40` MCC ($T=2.0$) on `0.05<=H_s<=0.45, blank<=0.94`; immutable $\theta_0$ KL (`0.20` on `H_s<0.05`) + $L_2$ (`0.015`); single joint `optimizer.step()` | `feature_projection` + LN layers `0..5` (**`19,456` params**); `AdamW`, constant `lr=5e-5`, `grad_clip=1.0`, `steps_per_batch=1`, `adapt_bs=4` | Static KL & $L_2$ anchor toward $\theta_0$ only; accepts `8/8` windows | Evaluate $\theta_w$ at window $w$ on Held-Out EDACC (zero test-clip updates) |
| **8. `ua_wer_gate`** (`UA-SUTA + WER-Only Gate`) | Gate ablation isolating overall WER canary vs demographic disparity bounds | Identical `UA-SUTA` joint objective | Identical `19,456` params, `lr_0=5e-5` | **Overall-WER-only uniform sequential Bonferroni Canary gate** ($m=2$: overall vs Static & Live) + complete atomic rollback + `0.5x` LR backoff (`min 1e-5`) | Evaluate post-gate live model at window $w$ (zero test-clip updates) |
| **9. `ua_dsg_ctta`** (`Full Proposed v2 Gate`) | Proposed full controller ([`suta.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/suta.py) + `v2` [`gate.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/v2/gate.py)) | Identical `UA-SUTA` joint objective | Identical `19,456` params, `lr_0=5e-5` | **Full `v2` $m=15$ UCB-verified uniform sequential Bonferroni Canary gate** + complete atomic rollback (`weights, optimizer, scheduler, bank/buffers, RNG`) + `0.5x` LR backoff | Evaluate post-gate live model at window $w$ (zero test-clip updates) |

### 1.2 Separate Tier 2 — Test-Time Per-Utterance Target Adaptation References (`Not Counted Among 9 Cross-Corpus Arms`)

| Reference ID & Label | Provenance & Exact Spec | Why Reported Separately |
|---|---|---|
| **`tier2_episodic_suta`** (`Faithful Episodic SUTA`, Interspeech 2022) | **Exact official reproduction:** `DanielLin94144/Test-time-adaptation-ASR-SUTA` (`main.py`, `CH.sh`/`CV.sh`): restores $\theta_0$ + AdamW before *every* clip, `em_coef=0.30, T=2.5, non_blank=True, reweight=True, LN+Feat, lr=2e-5, steps=10`, unlabelled per utterance (`bs=1`) | Performs `10` backprop updates directly on each target EDACC test clip rather than transferring cross-corpus CV27 state (`10x` inference latency) |
| **`tier2_dsuta_full`** (`DSUTA Fast+Slow Inference Reference`, EMNLP 2024) | Uses continual `dsuta_slow` checkpoint $\phi_w$ at window `W8` **plus** fast adaptation $A(\phi_w, x_{\text{test}})$ for **$N=5$ steps** (`5step.yaml`) per EDACC test clip before decoding & discarding | Separates slow CV27 meta-transfer ($\phi_w$, Arm 4) from per-utterance test-clip fast adaptation ($N=5$) |

*(Notes on DMSUTA ambiguity & deviation disclosure: In Wang et al. 2025 Sec. 4.2, prose writes "2 multiples" while Table 5 sweeps $\gamma_c \in [1.0, 1.3]$ with optimum $\gamma_c = 1.2$ [`25.22%`], and Table 6 peaks at $\tau_v = 6.0$ [`25.22%`]. Furthermore, `Conf_i`, `Var_i`, $\epsilon_c$, and $\epsilon_a$ formulas/constants lack public source code, and clean-speech probabilities exceed `0.833`. Accordingly we implement `conf_mult=1.2` with a `min(0.99, ...)` ceiling, `var_mult=6.0`, and all 5 named waveform augmentations, explicitly classifying `dmsuta_bank` as a **DMSUTA-inspired independent baseline** with documented deviations rather than claiming exact code parity.)*

---

## 2. Formal `v2` Canary Safety Gate Specification (`dsg.py`)

### 2.1 Complete Hypothesis Family ($m = 15$ Simultaneous Criteria per Window)
For $K = 4$ linguistically annotated EDACC strata (`ExpandingCircle_L2`, `OuterCircle_English`, `UK_British_Isles`, `US_Mainstream`), every UCB hypothesis evaluated at window $w$ is **explicitly included in $m$**—zero uncounted or UCB-less safety claims:

| ID | Criterion Name | Point Guard (Hard Gate) | Paired Bootstrap UCB Criterion ($\text{UCB}_{1-\alpha_{\text{hyp}}}$) | Role |
|---|---|---|---|---|
| **1** | `Overall_vs_Static` | $\hat{\Delta}_{\text{cand-static}} \le 0.0\text{ pp}$ | $\le +1.50\text{ pp}$ | Prevent cumulative degradation below $\theta_0$ |
| **2** | `Overall_vs_Live` | $\hat{\Delta}_{\text{cand-live}} \le 0.0\text{ pp}$ | $\le +1.50\text{ pp}$ | Prevent step-wise WER degradation |
| **3–6** | `Stratum_vs_Live` ($g=1..4$) | $\hat{\Delta}_{g,\text{cand-live}} \le +0.60\text{ pp}$ | $\le +3.50\text{ pp}$ | Step-wise subgroup protection |
| **7–10** | `Stratum_vs_Static` ($g=1..4$) | $\hat{\Delta}_{g,\text{cand-static}} \le +0.60\text{ pp}$ | $\le +3.50\text{ pp}$ | Cumulative subgroup non-regression |
| **11** | `WorstGroup_vs_Live` | $\max(\text{worst}_c-\text{worst}_l,\; c_{g^*_l}-l_{g^*_l}) \le +0.60\text{ pp}$ | **$\le +2.00\text{ pp}$** *(Newly UCB-gated)* | Worst-performing stratum step protection |
| **12** | `WorstGroup_vs_Static` | $\max(\text{worst}_c-\text{worst}_s,\; c_{g^*_s}-s_{g^*_s}) \le +0.60\text{ pp}$ | **$\le +2.50\text{ pp}$** *(Newly UCB-gated)* | Worst-performing stratum cumulative cap |
| **13** | `BestGroup_vs_Live` | $\max(\text{best}_c-\text{best}_l,\; c_{\tilde{g}_l}-l_{\tilde{g}_l}) \le +0.50\text{ pp}$ | **$\le +1.50\text{ pp}$** *(Newly UCB-gated)* | Prevent levelling-down of best group (step) |
| **14** | `BestGroup_vs_Static` | $\max(\text{best}_c-\text{best}_s,\; c_{\tilde{g}_s}-s_{\tilde{g}_s}) \le +0.50\text{ pp}$ | **$\le +1.50\text{ pp}$** *(Newly UCB-gated)* | Prevent cumulative levelling-down |
| **15** | `Disparity_vs_Live` | $\hat{D}_{\text{cand}} - \hat{D}_{\text{live}} \le 0.0\text{ pp}$ | $\le +3.50\text{ pp}$ | Monitor cross-stratum gap growth |

*(Abbreviated gate `Arm 8 ua_wer_gate` uses IDs `1–2` ONLY with **`m = 2`** and no subgroup/disparity checks.)*

### 2.2 Sequential Multiplicity Control, Error-Control Scope & Bootstrap Tail Resolution
- **Error-Control Scope Clarification & Nominal Bonferroni Allocation (No Overclaimed Finite-Cluster FWER Proof):**
  - **Online Deployment Controller (`error_control_scope = "per_trajectory"`):** Uses **nominal uniform Bonferroni allocation** of $\alpha_{\text{seq}} = 0.05$ across $W = 8$ looks $\times$ $m = 15$ criteria ($m_{\text{eff}} = 120$ hypotheses, $\alpha_{\text{hyp}} = 4.1667 \times 10^{-4}$, `99.9583%` UCB). Because these extreme-tail bootstrap quantiles rely on **`20` Canary conversations** (`4`–`7` clusters per block), true marginal coverage in the `0.04%` tail cannot be formally guaranteed from $N=20$ clusters alone; this rule is strictly described as **nominal uniform Bonferroni allocation** (`formal_fwer_proven = False`), not a proven frequentist FWER theorem.
  - **Experiment-Wide Research Sensitivity (`research_cross_seed_scope = "cross_seed_experiment"`):** Across $5$ stream seeds $\times$ $8$ looks $\times$ $15$ criteria ($600$ hypotheses, $\alpha_{\text{hyp}} = 8.3333 \times 10^{-5}$, `99.9917%` UCB), logged strictly as a **post-hoc research-level diagnostic requiring `B >= 1,000,000`** (`83.3` tail draws; `200,000` is insufficient because `16.7` tail draws produced `0.217 pp` jitter on `ucb_d`). Never conflated with or substituted for the online `120`-hypothesis deployment rule.
- **Fail-Closed Numerical Indeterminacy Rule (`mc_indeterminacy_tol = 0.02 pp`):** Whenever all nominal point + UCB criteria pass but ANY active UCB lies within `0.02 pp` of its threshold (`0 <= margin - UCB < 0.02 pp`), `evaluate_v2_dsg_gate` triggers an independent-seed confirmation bootstrap (`seed + 10007`) and **fails closed** (`MC_NUMERICAL_INDETERMINACY`) unless both independent seeds clear the indeterminacy band safely.
- **Locked Within-Run Allocation Rule (Uniform Sequential Bonferroni Allocation — NOT Pocock Spending):**
  - Full DSG (`m = 15`, $W = 8$ windows): $\alpha_w = 0.05 / 8 = 0.00625$, $\alpha_{\text{hyp}} = 0.05 / (8 \times 15) = 4.1667 \times 10^{-4}$, **$\text{UCB Percentile} = 99.9583\%$** (`B_gate = 200,000` + indeterminacy guard).
  - Acoustic Stress (`m = 15`, $W = 6$ phases): $\alpha_w = 0.05 / 6 = 0.008333$, $\alpha_{\text{hyp}} = 0.05 / (6 \times 15) = 5.5556 \times 10^{-4}$, **$\text{UCB Percentile} = 99.9444\%$**.
  - WER-Only Gate (`m = 2`, $W = 8$): $\alpha_{\text{hyp}} = 0.05 / (8 \times 2) = 0.003125$, **$\text{UCB Percentile} = 99.6875\%$**.
- **Bootstrap Tail Resolution Verification (`120` vs `600`):** Across Stage 3A real-Canary empirical sweeps (`full_gpu_v1/seed_42`, `20` conversations): for `m = 120`, `B = 200,000` yielded `<= 0.0088 pp` diff vs `500,000`, AND across `5` independent RNG seeds (`42..404`) showed why `+1.4892%..+1.5125%` boundary crossings require the explicit fail-closed numerical indeterminacy rule above. For `m = 600`, `B = 200,000` is inadequate (`0.217 pp` jitter at `16.7` tail draws) whereas `B = 1,000,000` stabilizes at `83.3` upper-tail draws. Regardless of $B$, the effective independent Canary sample remains strictly **`20` conversations (`4–7` blocks per stratum)**.

### 2.3 Transactional Rollback & LR Schedule
- Before window $w$ gradient updates: snapshot trainable weights + complete AdamW state (`exp_avg`, `exp_avg_sq`, `step`) via [`snapshot_trainable_state`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/models.py) and assert static anchor immutability via `verify_static_anchor_immutable`.
- If ANY criterion in Table 2.1 fails: execute [`restore_trainable_state`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/models.py) (verifying `max |theta_restored - theta_live| == 0` and bit-exact AdamW state restore) and apply `eff_lr = max(min_lr, eff_lr * 0.5)` (`min_lr = 1.0e-5`).

---

## 3. Predeclared Statistical Analysis Specification

### 3.1 Estimands (One Canonical Definition Each)
1. **Primary Overall WER (`Pooled Seed-Averaged Counts`):** On fixed `21`-conversation Held-Out Test (`944` clips), let $\overline{E}_{k,c} = \frac{1}{5}\sum_{s \in \mathcal{S}} (S_{k,s,c} + D_{k,s,c} + I_{k,s,c})$. Primary WER for arm $k$ is $\widehat{\text{WER}}_k = \sum_c \overline{E}_{k,c} / \sum_c R_c$. Also report `mean ± std` (`min..max`) over the 5 seeds separately to distinguish **stream-order variability** from test-set cluster uncertainty ($N_{\text{conv}} = 21$).
2. **Primary Disparity Estimand (`Pooled-Count Max–Min Gap + Fixed Extremes`):**
   - Primary point disparity: $\widehat{D}_{\text{obs}}(k) = \max_g \widehat{\text{WER}}_{k,g} - \min_g \widehat{\text{WER}}_{k,g}$ on $\overline{E}$, accompanied by per-seed mean disparity.
   - Because `max - min` creates asymmetric finite-sample Jensen bias across small strata ($E^*[D^*] > D_{\text{obs}}$ by `+4.0` to `+4.85 pp` in `full_gpu_v1`), **always report:**
     - Exact **`observed_diff`** $= \widehat{D}_{\text{obs}}(A) - \widehat{D}_{\text{obs}}(B)$ as the point estimate;
     - **`boot_mean`** and **bias-corrected CI / BCa 95% CI** alongside percentile 95% CI, explicitly flagging `worst_argmax` swap frequency;
     - **Fixed-identity disparity contrast** ($\Delta_{\text{OuterCircle}} - \Delta_{\text{UK\_British}}$, free of `max/min` swap bias).

### 3.2 Cluster-Bootstrap & Probability Definitions (`Unstratified Primary + Exact NI/CI Separation`)
- **Primary Cluster-Bootstrap Design (`unstratified_rejection`):** Because `9` of `20` EDACC Canary conversations contain two strata (mixed dyads), assigning mixed conversations solely into rarest-stratum quotas distorts sampling weights. Therefore, **both** the Canary gate (`B = 200,000`) and Held-Out inference (`B = 20,000`, `seed=42`) lock **unstratified whole-conversation rejection bootstrap** (`1 / N_conv` uniform whole-conversation sampling rejecting draws missing any stratum; measured `3.85%` rejection rate on EDACC Canary) as primary, retaining **rarest-block stratified** + **speaker-cluster (`42` speakers)** strictly as secondary sensitivity analyses.
- **Strict Probability Field Separation in JSON & Paper Tables:** Never equate $\widehat{\Pr}^*(\Delta > 0)$ or bootstrap NI exceedance probabilities with frequentist p-values. Every contrast outputs:
  - `observed_diff`: Sample contrast $\hat{\Delta}_{\text{obs}}$ and `jackknife_se` (leave-one-conversation-out cluster SE).
  - `ci_95`: `[ci_low, ci_high]` (`2.5%` / `97.5%` percentile CI), **`ci_95_basic`** (reflected $[2\hat{\Delta}_{\text{obs}} - q_{97.5}, 2\hat{\Delta}_{\text{obs}} - q_{2.5}]$ — never called BCa), and genuine **`ci_95_bca`** (bias-corrected and leave-one-conversation-out jackknife accelerated interval).
  - `boot_prob_worse`: Descriptive $\widehat{\Pr}^*(\Delta^* > 0)$ — explicitly reported as *"bootstrap probability of WER increase"*, never called a p-value.
  - `p_two_sided_cluster_t` & `p_two_sided_centered_hall_wilson`: Cluster-jackknife Student-$t$ ($df = N_{\text{conv}} - 1$) two-sided p-value (primary for Holm-Bonferroni) paired alongside Hall & Wilson (1991) null-centered translation bootstrap p-value.
  - **Non-Inferiority Inference vs Descriptive Exceedance (`UA_DSG_vs_Static` Primary):**
    - **`boot_prob_exceeds_ni_margin`**: Descriptive $\widehat{\Pr}^*(\Delta^* \ge +0.50\text{ pp})$ (explicitly descriptive bootstrap exceedance probability, **NOT** called a p-value).
    - **Primary Formal NI Test:** At $\Delta_{\text{NI}} = +0.50\text{ pp}$ (`+0.0050`) and one-sided $\alpha_{\text{NI}} = 0.025$, non-inferiority is declared iff **BOTH** the one-sided $97.5\%$ BCa upper confidence bound **`ni_ucb_975_bca < +0.50 pp`** AND cluster-jackknife one-sided Student-$t$ p-value **`ni_p_value_cluster_t < 0.025`** (`df = N_conv - 1`). Any secondary arm NI checks are Holm-Bonferroni adjusted. A non-significant two-sided difference (`p >= 0.05`) never implies non-inferiority.

### 3.3 Mandatory Strictly Deferred Counterfactual & Held-Out Scoring
During trajectory execution (`run_v2_arm_trajectory`), ONLY unlabelled candidate hypotheses are recorded prior to atomic rollback (`pre_rollback_cand_preds`), with zero Held-Out transcript access and zero Held-Out scores inside runtime logs. **Strictly AFTER all trajectories, seeds, and gate decisions finish**, `evaluate_deferred_heldout_suite` invokes `IsolatedOfflineEvaluator` to score counterfactual candidates and final Held-Out predictions into:
1. **Useful Acceptance:** Accepted AND Held-Out $\Delta\text{WER} < 0$.
2. **Uncertain vs Confirmed False-Safe Acceptance:** Accepted AND Held-Out $\Delta\text{WER} > 0$ — **Uncertain regression** when 95% CI includes `0`; **Confirmed false-safe acceptance** when 95% CI lies strictly $> 0$.
3. **Useful Rejection:** Rejected AND counterfactual Held-Out $\Delta\text{WER} > 0$.
4. **Conservative / Missed-Gain Rejection:** Rejected AND counterfactual Held-Out $\Delta\text{WER} < 0$.
Report aggregate gate **Safe-Accept Precision**, **Harmful-Update Recall (Rejection Rate)**, and **False-Safe Rate** (and compare against `ua_wer_gate`!).

---

## 4. Sealed External Evaluation Specification

All three external benchmarks remain **100% isolated** from stream adaptation, Canary gating, and threshold selection:

1. **Primary New Sealed Benchmark — `apptek-com/apptek_callcenter_dialogues` (`leaderboard_shortform`):**
   - **Data & Scope Compliance:** `166` calls (`17,749` segments `< 30s`, `25.61` segment hrs, `155` speakers, `76` connected components across `14` accents). Strictly **inference-only on frozen post-CV27 checkpoints (`Static`, `CSUTA`, `DSUTA-Slow`, `AWMC`, `DMSUTA-Bank`, `UA-SUTA`, `UA-WER-Gate`, `UA-DSG`)** — **NO `Episodic SUTA`, NO `DSUTA-Full`, and zero backprop/adaptation on AppTek audio** (`README.md` Out-of-Scope restriction compliance).
   - **Scoring:** Official `score.py` pipeline (`Whisper EnglishTextNormalizer` + `word_mappings.word_dict_to_map` + `jiwer`).
   - **Statistical Reporting:** Primary paired inference (`Overall WER`, paired arm contrasts, non-inferiority checks) via **`76` connected-component-clustered bootstrap ($B = 20,000$)**; `4` coarse regional groupings (`NorthAmerica: 22 comps`, `UK_IE_Inner: 26 comps`, `OuterCircle: 18 comps`, `ExpandingCircle_L2: 10 comps` — exact `leaderboard_shortform` component counts verified in metadata audit); all `14` per-accent WERs reported **descriptively only** (`4`–`8` components per accent, explicitly labeled underpowered for confirmatory accent claims).
2. **Corpus-Separated Domain Benchmark — `westbrook/English_Accent_DataSet`:**
   - All frozen post-CV27 checkpoints evaluated **strictly by source (`vctk`, `voxpopuli`, `edacc`)**, speaker-clustered bootstrap per corpus (no pooling across corpora).
3. **Scripted British Isles Benchmark — `ylacombe/english_dialects`:**
   - All frozen post-CV27 checkpoints evaluated across the `5` configurations (`390` clips, `50` speakers), speaker-clustered bootstrap, reported completely separate from conversational EDACC and AppTek.

---

## 5. Locked Execution Matrix, Data Partitions, Budget & Output Schema

### 5.1 Partitions & Hygiene Lock
- **Unlabelled Adaptation Stream:** Exact local CV27 unexposed pool (`17,375` `.mp3` clips; `1,600` exposed manifest clips excluded; `require_exact_cv27=true`, `allow_hf_fallback=false`). **`5` stream seeds: `[42, 101, 202, 303, 404]`** × `8` windows × `400` clips = `3,200` clips/seed (`16,000` clip-steps across seeds).
- **Canary Sentinel (DSG / WER-Gate Only):** Existing `20` EDACC conversations (`40` speakers, `775` clips).
- **Unseen Held-Out Test (Final & Offline Counterfactual Audit Only):** Existing `21` EDACC conversations (`42` speakers, `944` clips). *Config fixes before freeze:* map `"Irish English": "UK_British_Isles"` cleanly in YAML and add `\(\([^)]*\)\)` removal inside `normalize_text()`.
- **Acoustic Stress Stream & Gate Horizon:** Separate `6`-phase non-stationary stream (`720` clips: `W1 L2 Clean -> W2 Mod Noise -> W3 Babble -> W4 Reverb -> W5 Sev Noise -> W6 L2 Recovery`) evaluated on Unseen EDACC Held-Out Test across all arms + `Episodic SUTA` & `DSUTA-Full`. The acoustic stress controller explicitly uses `n_windows = 6` (`15 x 6 = 90` trajectory hypotheses, nominal $\alpha_{\text{hyp}} = 0.05/90 = 5.556 \times 10^{-4}$), preserving the primary CV27 stream horizon at `n_windows = 8` (`15 x 8 = 120` hypotheses).
- **Immutable Checkpoint & Dataset Provenance Lock:** Primary ASR model (`facebook/wav2vec2-base-960h@22aad52d435eb6dbaf354bdad9b0da84ce7d6156`) and all HF datasets (`edinburghcstr/edacc@d9ae7bd344f0562b766ec93ee5ce8f2f9568ce66`, `apptek-com/apptek_callcenter_dialogues@8e1faa723f9b65fccc1ffb701323ec707ceb3b97`, `westbrook/English_Accent_DataSet@7b840c4249fdb79e196bef1f747bccde5eedb4fc`, `ylacombe/english_dialects@ed3d69abb765fd304ccdcc646ec6ca3c49740d15`) require explicit 40-char commit SHAs (fail closed if missing or mutable).

### 5.2 Two-Stage Execution Discipline (`No Peeking / Tuning on Final Held-Out`)
1. **Stage 3A — Engineering & Verification Run (`v2_eng_debug`, isolated directory):**
   - Implement the `9` Tier 0/1 arms (`legacy_ungated_continual`, `csuta`, `dsuta_slow`, `awmc`, `dmsuta_bank`, `ua_suta_nogate`, `ua_wer_gate`, `ua_dsg_ctta`, `static`), the `2` separate Tier 2 references (`tier2_episodic_suta`, `tier2_dsuta_full`), uniform sequential Bonferroni $m=15$ gate + extreme-tail convergence diagnostic, complete atomic rollback (`weights, optimizer, scheduler, bank/buffers, controller, RNG`), and architecturally isolated Held-Out evaluator + AppTek `leaderboard_shortform` inference-only pipeline.
   - Run **unit tests + synthetic fixture checks + real-Canary Monte Carlo tail stability sweep (`50k/100k/200k/500k`)** without launching Stage 3B or inspecting Held-Out outcomes. Complete `STAGE3A_ENGINEERING_REPORT.md` and stop for Stage 3B authorization.
2. **Stage 3B — Frozen Confirmatory Run (`results/v2_research/`, ONLY after separate approval):**
   - Execute full **9 Tier 0/1 arms × 5 seeds `[42, 101, 202, 303, 404]`** + **2 Tier 2 EDACC Test references (`tier2_episodic_suta`, `tier2_dsuta_full`)** + **Acoustic Stress** + **Sealed External Suite (`AppTek leaderboard_shortform` inference-only, `westbrook`, `english_dialects`)** with zero hyperparameter edits.

### 5.3 Estimated Compute & Storage Resources (Kaggle Dual Tesla T4 / Colab)
- Anchored to verified `full_gpu_v1` `T4` runtime (`~13 min` per continual CV27 arm/seed):
  - Per seed (`9` continual/checkpoint arms + `DMSUTA` `6`-model bank `4`-aug overhead + `Episodic SUTA` `10 × 944` steps + `50,000` gate bootstrap): estimated **`~2.5–3.5 hours / seed`** on 1 T4 (**`~12.5–17.5 GPU-hours` total** for 5 seeds; **`~6–9 hours` wall time** split across dual Kaggle T4s as seeds `[42, 101, 202]` and `[303, 404]`).
  - **Acoustic Stress + External Suite (`AppTek 25.6h` × 8 frozen arms + `westbrook` + `dialects`):** estimated **`~2.5–4.0 GPU-hours`**.
  - Total Stage 3B budget: **`~15–21 T4 GPU-hours`**; peak VRAM well within `14.56 GB` (`wav2vec2-base-960h` uses `~3.16 GB`; `DMSUTA` `m=6` LayerNorm+Feat banks share frozen encoder backbone or hold compact trainable dicts `< 0.5 GB` overhead); disk cache for CV27 + EDACC + AppTek `.npy` waveforms `~12–18 GB` (temporary external cache kept out of Git). *(Exact timings will be confirmed and updated from Stage 3A benchmark profiling before Stage 3B launches.)*

### 5.4 Canonical Output Schema (`results/v2_research/`)
```text
results/v2_research/
  frozen_experiment_v2.yaml          # Exact locked hyperparameters & margins
  git_commit.txt                     # Frozen commit SHA prior to Stage 3B
  edacc_inventory.json               # 41-conv disjointness proof
  seed_{42,101,202,303,404}/
    static_{sentinel,test,stream}.csv
    {arm}_stream.csv                 # Prequential CV27 predictions/entropy
    {arm}_sentinel_history.csv
    {arm}_test_history.csv
    {arm}_counterfactual_cand_test.csv   # Offline pre-rollback audit ONLY
    seed_results_v2.json
  acoustic_stress/
    stress_{arm}_{stream,sentinel_history,test_history,counterfactual_cand_test}.csv
    stress_summary_v2.json
  external/
    apptek_shortform_{arm}_segments.csv
    apptek_shortform_76comp_summary.json
    westbrook_by_corpus_summary.json
    english_dialects_summary.json
  suite_summary_v2.json              # Multi-seed pooled + per-seed + NI + Holm + Gate Precision/Recall
  UA_DSG_CTTA_v2_Report.pdf
```
