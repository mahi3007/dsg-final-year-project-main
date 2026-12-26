# Contribution Statement, Claim Boundaries & Minimal Experiment Plan (Phase 2 — Deliverable 3)

**Purpose:** Finalize what the frozen `full_gpu_v1` run legitimately establishes, present the statistical usefulness audit of every accepted DSG window with paired uncertainty, decide explicitly whether `"Disparity-Safe"` remains justified in the paper title/abstract, and specify the minimal real-data experiments required for **Option A** (immediate publication target) versus **Option B** (stronger follow-on study).

---

## 1. Explicit Naming & Claim Decision: Is `"Disparity-Safe"` Justified?

> **DECISION: REMOVE `"Disparity-Safe"` FROM THE PAPER TITLE AND ABSTRACT.**  
> **Approved Positioning:** *"Canary-Supervised Safety Gating for Cross-Corpus Continual Test-Time Adaptation in Accented ASR"* (or *"Preventing Continual Adaptation Collapse via Canary-Gated Anchoring and Subgroup Monitoring"*).

### Why `"Disparity-Safe"` Must Not Appear as a Primary Claim Yet
1. **Observed Disparity Increased Relative to Ungated SUTA:** Observed 3-seed disparity is **`7.5139%`** for `UA-DSG-CTTA` vs **`6.0595%`** for `Ungated SUTA` (**`+1.4544 pp`** higher). The paired bootstrap mean (`+0.5888 pp`, 95% CI `[-2.67, +3.23]%`, `p_worse = 0.619`) fails to show any significant disparity improvement over `Ungated SUTA`, and vs `Static` (`7.8043%`), the small point reduction (`-0.2904 pp`, bootstrap CI `[-0.70, +0.16]%`, `p = 0.081`) is statistically inconclusive.
2. **Formal Gate Coverage Gaps:** As verified in [`dsg.py:165-182`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/dsg.py#L165-L182), `pass_worst` (`<= +0.60 pp`) and `pass_best` (`<= +0.50 pp`) are excluded from `num_hypotheses = 11` and checked purely via point estimates without UCB bounds. In `full_gpu_v1`, `Seed 42 W6` (`ucb_best_live = +0.00580`) and `Seed 202 W2` (`ucb_best_live = +0.00557`) were accepted while their `99.5455%` UCBs exceeded the `0.005` (`0.50 pp`) limit. Additionally, `8` sequential Canary looks across windows lack sequential error control across looks.
3. **Coarse Strata & Limited Group Power:** `UK_British_Isles` (`4` blocks, `5` speakers) and `US_Mainstream` (`4` blocks, `8` speakers) are coarse linguistically grouped strata with `7/21` mixed-stratum conversations, lacking the statistical power needed to prove demographic fairness guarantees.

**Defensible Core Research Question:**  
> *Can a Canary-supervised statistical safety controller prevent harmful parameter drift and catastrophic recognition regression during cross-corpus continual ASR adaptation, while monitoring worst- and best-performing speaker groups to prevent levelling-down artifacts?*

---

## 2. Retrospective Gate Usefulness Analysis (With Uncertainty)

To evaluate whether the labelled EDACC Canary (`20` convs, `775` clips) predicts safety on unseen EDACC Held-Out Test (`21` convs, `944` clips), every window of `UA-DSG-CTTA` across main (`24` windows) and stress (`6` windows) runs was audited retrospectively using `paired_conversation_cluster_bootstrap` (`B = 5,000`) between consecutive post-window Held-Out checkpoints (`suite_summary.json` + per-window CSV histories, never exposed to DSG during execution).

| Window | Gate Decision | Canary $\Delta$WER (`UCB_Static` / `UCB_Live`) | Held-Out Obs $\Delta$WER | Held-Out Boot $\Delta$WER (95% Conv CI), $p_{\text{worse}}$ | Held-Out Per-Stratum Obs $\Delta$WER (`Exp / Out / UK / US`) | Retrospective Classification |
|---|---|---:|---:|---|---|---|
| **Main S42 W3** | `ACCEPT` | `-0.063 pp` (`+0.044 / +0.044`) | **`+0.091 pp`** | `+0.090% [-0.044, +0.216]%`, `p=0.919` | `-0.03 / +0.06 / +0.16 / +0.17` | **Potential false-safe accept** *(CI straddles 0)* |
| **Main S42 W6** | `ACCEPT` | `-0.027 pp` (`+0.124 / +0.148`) | **`+0.023 pp`** | `+0.024% [-0.068, +0.119]%`, `p=0.715` | `-0.10 / -0.06 / +0.21 / 0.00` | **Potential false-safe accept** *(CI straddles 0)* |
| **Main S101 W5** | `ACCEPT` | `-0.091 pp` (`+0.048 / +0.048`) | **`+0.053 pp`** | `+0.052% [-0.038, +0.142]%`, `p=0.896` | `+0.07 / 0.00 / +0.11 / +0.03` | **Potential false-safe accept** *(CI straddles 0)* |
| **Main S202 W2** | `ACCEPT` | `-0.118 pp` (`+0.224 / +0.224`) | **`+0.091 pp`** | `+0.090% [-0.132, +0.298]%`, `p=0.801` | `-0.20 / +0.03 / +0.42 / +0.03` | **Potential false-safe accept** *(CI straddles 0)* |
| **Main (20 other)** | `REJECT (20/24)` | `-0.027` to `+0.127 pp` | `—` | *Counterfactual candidate unlogged (`runner.py:566`)* | `—` | **Unobservable without counterfactual logging** |
| **Stress W2** *(Mod Noise)* | `ACCEPT` | `-0.072 pp` (`+0.125 / +0.125`) | **`+0.175 pp`** | **`+0.178% [+0.062, +0.298]%`, `p=0.9992`** | `—` | **Confirmed false-safe accept** *(95% CI > 0)* |
| **Stress W3** *(Babble)* | `ACCEPT` | `-0.018 pp` (`+0.166 / +0.102`) | **`+0.107 pp`** | **`+0.106% [+0.017, +0.194]%`, `p=0.9922`** | `—` | **Confirmed false-safe accept** *(95% CI > 0)* |
| **Stress W1, W4–6** | `REJECT (4/6)` | `+0.027` to `+0.091 pp` | `—` | *Counterfactual candidate unlogged* | `—` | **Blocked severe drift (`UA-SUTA` `56.34%`, `Ungated` `56.83%`)** |

### Key Analytical Conclusions from Usefulness Audit
1. **Main cross-corpus run (`CV27` $\rightarrow$ `EDACC`):** None of the `4/24` accepted updates proved statistically harmful individually (`95%` CIs all span `[-0.13, +0.30]%`), nor did any improve overall WER. Notably, `UK_British_Isles` accumulated `+0.30 pp` (`[+0.19, +0.49]%`, `p_worse = 1.000` cumulatively) across those accepts—explained because Canary `pass_best` lacked UCB bounds (`S42 W6`, `S202 W2`) and CV27 noise-free read speech favors L2 slightly (`-0.09 pp` cumulative `ExpL2`) while slightly shifting British English calibration.
2. **Acoustic stress run:** Under covariate-shifted moderate noise (`W2`) and babble (`W3`), Canary point improvements of `-0.072 pp` and `-0.018 pp` led to **statistically confirmed small false-safe regressions** (`+0.175 pp` and `+0.107 pp`), demonstrating that `pt <= 0` without counterfactual precision auditing over-trusts small noisy Canary fluctuations—even while `W4–W6` rejections demonstrably prevented `UA-SUTA`'s `+0.95%` and `Ungated SUTA`'s `+1.45%` degradation.
3. **Diagnostic Fix Required Next:** Log post-adaptation candidate Held-Out predictions *before* rollback inside [`runner.py:560–594`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/runner.py#L560-L594) strictly as a sealed offline research audit (never touched by the gate) so true Gate Precision/Recall across the `20` rejected windows can be quantified.

---

## 3. What Frozen `full_gpu_v1` Establishes vs What Remains Untested

| Verified / Established by `full_gpu_v1` (Keep Frozen as Historical Reference) | Untested / Unestablished Gaps Blocking Journal or Top-Conference Claims |
|---|---|
| Unconstrained continual SUTA (`steps=2, tau_blank=1.0`, LN-only) degrades cross-corpus EDACC WER by `+2.88 pp` (`[+2.20, +3.55]%`) and creates a `-1.74 pp` observed disparity illusion by hurting `UK_British_Isles` (`+3.08 pp`) more than `OuterCircle` (`+1.33 pp`). | Comparison against **Episodic SUTA (2022)**, **DSUTA (2024)**, **DMSUTA (2025)**, and **AWMC (2023)** under fair aligned configurations on the exact same streams. |
| Explicit blank+entropy masking + lower-layer scoping + immutable static KL/$L_2$ anchoring (`UA-SUTA`) removes ~81% of collapse (`+2.88 pp -> +0.54 pp`, `p_worse=0.997`). | Ablations isolating **individual components** (`tau_blank`, `H_max`, static KL, static $L_2$, `steps=1` vs `2`, `WER-only gate` vs `DSG gate`). |
| Adding Canary gating (`UA-DSG-CTTA`) recovers a further `-0.46 pp` (`[-0.77, -0.14]%, p=0.003`), holding drift to `0.020–0.053` and protecting against severe noise/reverb shifts (`55.67%` vs `56.83%`, `+1.45%` vs `+0.28%`). | **True target-domain CTTA** (all `full_gpu_v1` adaptation used CV27 read speech; `UA-DSG` does not beat `Static`, `+0.09 pp` `[-0.05, +0.21]%`). |
| Observed disparity (`+1.45 pp` vs Ungated) differs from Jensen-shifted bootstrap mean (`+0.59 pp`, CI `[-2.67, +3.23]%`). | Gate usefulness on **rejected windows** (true/false rejection rates) and **sequential $\alpha$-spending + UCB-gated `pass_worst/pass_best`**. |
| `westbrook` (`vctk 7.24%, voxpopuli 29.79%, edacc 51.54%`) proves >44 pp domain-corpus confounding. | Adaptation generalization on external benchmarks (`westbrook`, `english_dialects`, or sealed **`AppTek Call-Center Dialogues`**). |

---

## 4. Minimal Experimental Roadmaps: Option A vs Option B

### Option A — Immediate Publishable Route (Interspeech / ICASSP / IEEE ASRU Target)
Builds on the exact validated CV27 $\rightarrow$ EDACC + Acoustic Stress paradigm, positioned honestly as **Cross-Corpus Continual ASR Adaptation with Canary Safety Gating**, fixing every statistical and baseline flaw identified in Phase 1 & 2 into a new versioned run (`v2_research`):

1. **Statistical & Code Corrections Required Prior to `v2_research` (Small Targeted Diff):**
   - **Multiplicity & UCB Consistency (`dsg.py`):** Either (a) add `ucb_worst_live`/`ucb_worst_static`/`ucb_best_live`/`ucb_best_static` to the formal Bonferroni/sequential gate (`m` updated explicitly, `B >= 25,000` with explicit pre-declared Pocock or O'Brien-Fleming sequential $\alpha$-spending across $W=8$ windows), OR (b) explicitly demote `pass_worst`/`pass_best` to point-estimate heuristic guards outside the statistical gate family; never conflate the two.
   - **Disparity Estimand (`metrics.py`, `runner.py`):** Output `observed_diff`, `boot_mean`, **BCa / bias-corrected CIs**, and **fixed-stratum (`OuterCircle - UK_British`) paired contrasts** alongside raw min/max bootstrap percentiles.
   - **Non-Inferiority Pre-Registration:** Pre-declare $\Delta_{\text{NI}} = +0.50\text{ pp}$ vs Static before running `v2_research` (`H0: WER_cand - WER_static >= +0.50 pp`).
   - **Counterfactual Candidate Logging (`runner.py`):** Evaluate and save pre-rollback candidate Held-Out predictions strictly for post-hoc Gate Precision/Recall & False-Safe Rate tables (`never` accessible to DSG).
   - **Config Hygiene:** Map `"Irish English"` properly in [`experiment.yaml`](file:///d:/dsg%20%20cta%20projet%20ctta/configs/experiment.yaml) and add `((...))` stripping in `normalize_text()`.

2. **Minimum Required Real-Data Runs for `v2_research` (On Exact Same CV27 $\rightarrow$ EDACC Splits + `5` Stream Seeds e.g. `42, 101, 202, 303, 404` + Acoustic Stress):**
   - **Baselines (`6` core arms):**
     1. `Static Wav2Vec2-base-960h`
     2. `Episodic SUTA` (faithful official config: reset/utterance, `non_blank=True`, `em_coef=0.3`, `reweight=True`, `T=2.5`, `steps=10`, `LN+Feat`, `lr=2e-5`)
     3. `Continual SUTA (CSUTA)` (DSUTA-paper faithful: `non_blank=True`, `steps=1`, `lr=2e-5`, `LN+Feat` — plus keeping legacy `Ungated SUTA` for continuity with `full_gpu_v1`)
     4. `DSUTA` (official `ASR-TTA` fast-slow + dynamic LII reset: `M=5, K=100, P=2, N=5` scaled cleanly to stream)
     5. `DMSUTA` (paper reproduction: bank `m=6`, EMA `0.94`, dual conf+aug variance selection, count/inactivity reset — clearly documented as our reproduction since authors released no code)
     6. `AWMC` (official `ASR-TTA/src/strategies/awmc.py` BitFit + EMA Leader `0.999`)
   - **Gate & Component Ablations (`3` essential runs):**
     7. `UA-SUTA (No Gate)`
     8. `UA-SUTA + WER-Only Canary Gate` *(overall non-regression only, omitting stratum/worst/best/disparity checks)*
     9. `UA-DSG-CTTA (Full Corrected Gate)`
   - **Sealed External Inference Evaluation (Zero Adaptation/Tuning on External Sets):**
     - Evaluate all frozen post-stream checkpoints from the `9` arms on **`AppTek leaderboard_shortform` (`166` calls, `76` connected speaker-dyad components, `155` speakers, `14` accents, `score.py` normalization)** reporting paired **76-component-clustered bootstrap CIs**, plus `westbrook` (strictly per-corpus `vctk/voxpopuli/edacc`) and `ylacombe/english_dialects`.
   - **Acoustic Stress Verification:** Run the `9` arms across the `6`-phase non-stationary stress stream (`720` clips) + reverse/repeated recovery sequence, logging all counterfactual candidate Held-Out errors to compute true Gate Safe-Accept Precision & Drift Protection.

---

### Option B — Stronger Follow-On Study (IEEE/ACM TASLP / Computer Speech & Language)
Only pursue **after** Option A is benchmarked, or if pursuing true **in-domain target conversational CTTA** (where adaptation stream matches target accent/conversation domain so adaptation actually has a chance to *beat* Static ASR):
- **Why Current Datasets Do Not Support Option B:**
  - `EDACC` (`41` eligible conversations total) is 100% exhausted by Canary (`20`) + Held-Out (`21`)—zero conversations remain for a target adaptation stream.
  - `AppTek Call-Center Dialogues` explicitly prohibits training/fine-tuning models without owner clearance (`Out-of-Scope Use`) and collapses to `77` connected components (`5–8` per accent; `3–8` per coarse stratum in a 3-way split), failing the `>= 20` independent cluster requirement.
- **What New Data Would Be Needed for Option B:**
  1. A conversational/spontaneous multi-accent English dataset **permitting adaptation research** containing at least **`>= 60` independent speaker-conversation components per target stratum** (allowing **`>= 20` independent clusters per split** in Adaptation Stream / Canary Sentinel / Held-Out Test with zero shared speakers or conversational partners), **AND**
  2. Verified verbatim manual transcripts (`>= 1.5h` Canary, `>= 3h` Held-Out) plus an explicitly unlabelled target conversational stream (`>= 5–10h`), **or** an explicit signed permission agreement if combining multiple clean conversational collections under a crossed corpus × accent statistical model (never pooling domain effects with accent effects).

---

## 5. Exact Alignment Check (`FINAL_PROJECT_REPORT.md` vs `full_gpu_v1`)
Before any paper text reuses `full_gpu_v1` historical numbers as motivation:
- Keep `full_gpu_v1` strictly frozen and unaltered (`commit acb4fca / 8b6d15f`).
- In manuscript text comparing against historical `full_gpu_v1`, cite **`+1.45%` (`[+1.07, +1.83]%`)** for `Ungated SUTA` acoustic stress vs Static (fixing the `+1.51% [+0.81, +2.38]%` discrepancy in [`FINAL_PROJECT_REPORT.md:149`](file:///d:/dsg%20%20cta%20projet%20ctta/FINAL_PROJECT_REPORT.md#L149)), and distinguish observed disparity (`+1.45 pp`) from `boot_mean` (`+0.59 pp [-2.67, +3.23]%`).
