# Disparity-Safeguarded Continual Test-Time Adaptation for Accented Automatic Speech Recognition (UA-DSG-CTTA)

**Final-Year Project Documentation & Defense Preparation Guide**  
**Frozen Experimental Run:** `full_gpu_v1` (Kaggle Dual Tesla T4, Commits `ee532ca` / `acb4fca`)  
**Primary Labelled Corpus:** `edinburghcstr/edacc` (Conversation-Disjoint Partitions)  
**Unlabelled Adaptation Stream:** Common Voice 27 Unexposed Pool (`17,375` eligible clips; `3,200` clips × `3` seeds)

---

## Part I — Project Report (Academic Submission Structure)

### 1. Introduction

Automatic Speech Recognition (ASR) models based on self-supervised speech representations achieve strong accuracy on standard read-speech benchmarks, yet their performance degrades sharply on spontaneous, conversational, and accented English speech. When deployed in real-world acoustic environments across diverse speaker populations, ASR models experience two simultaneous challenges:

1. **Accuracy Degradation Under Distribution Shift:** Unadapted static models exhibit high Word Error Rates (WER) on accented and non-native speech, spontaneous dialogue disfluencies, and channel corruptions.
2. **Cross-Group Performance Disparity:** Recognition quality varies substantially across speaker demographics—for example, speakers from Expanding Circle L2 or Outer Circle English backgrounds often suffer substantially higher error rates than mainstream US or UK English speakers.

Continual Test-Time Adaptation (CTTA) aims to update a deployed ASR model online using incoming **unlabelled** audio streams without accessing target test transcripts during adaptation. However, naive continual self-training (such as entropy minimization and Minimum Class Confusion) introduces a severe operational hazard: as adaptation proceeds across noisy, domain-shifted, or blank-heavy audio streams, the model can drift away from its pretrained acoustic-linguistic representations, silently degrading accuracy—or artificially narrowing disparity metrics by harming best-performing accent groups rather than helping disadvantaged groups.

This project designs, technically corrects, and rigorously evaluates **Uncertainty-Aware Disparity-Safeguarded Continual Test-Time Adaptation (UA-DSG-CTTA)** for Connectionist Temporal Classification (CTC) speech recognition (`facebook/wav2vec2-base-960h`), pairing phonetic utility-aware adaptation and immutable static anchoring with a statistically grounded **Disparity Safety Gate (DSG)** and transactional rollback mechanism.

---

### 2. Existing System

Two conventional baselines represent standard deployment regimes in ASR:

1. **Static Pretrained ASR Baseline (`facebook/wav2vec2-base-960h`):**
   - All network weights remain frozen after upstream pretraining/fine-tuning.
   - **Strength:** Zero parameter drift and deterministic, repeatable behavior (`55.39%` pooled WER on unseen EDACC conversations).
   - **Limitation:** Cannot adapt to evolving channel acoustics or incoming speaker distributions; exhibits a `7.80` percentage-point cross-stratum WER gap (`59.94%` on `OuterCircle_English` vs. `52.13%` on `UK_British_Isles`).

2. **Ungated Single-Utterance Test-Time Adaptation (Ungated SUTA):**
   - Continuously updates all LayerNorm parameters (`40,448` parameters across the network) on incoming unlabelled audio batches (`400` clips per window) using frame entropy minimization plus Minimum Class Confusion (MCC), accepting every window unconditionally (`8/8` windows).
   - **Technical weaknesses identified and empirically confirmed:**
     - **Confident CTC blank reinforcement:** Over `68%` of valid CTC frames in conversational speech are CTC blank predictions (`blank_id = 0`). Standard SUTA minimizes entropy over all valid frames (including confident silence/blank frames), reinforcing blank collapse and overconfident mispredictions.
     - **No anchor or KL tether:** Without anchoring to an immutable pretrained reference, weights drift continually across windows (`L2 drift = 1.74–1.80` across 8 CV27 windows), causing severe held-out WER degradation (`55.39% -> 58.27%` mean WER across 3 seeds, `+2.88` percentage points, `p < 0.001`).
     - **Misleading disparity ("levelling down"):** Ungated SUTA lowers nominal disparity from `7.80%` to `6.06%`, not by helping disadvantaged groups (`OuterCircle_English` *worsened* from `59.94%` to `61.27%`), but by degrading the best-performing stratum (`UK_British_Isles` worsened from `52.13%` to `55.21%`).

---

### 3. Proposed System

The proposed **UA-DSG-CTTA** architecture addresses continual adaptation instability through three coordinated technical layers without adding non-technical governance overhead:

1. **Selective LayerNorm Parameterization:** Updates only `feature_projection` and lower encoder LayerNorm parameters (`layers 0..5`, `19,456` trainable parameters), keeping lower convolutional acoustic filters, upper Transformer semantic layers (`6..11`), and the CTC vocabulary projection head frozen.
2. **Uncertainty-Aware Anchored SUTA (`UA-SUTA`):**
   - Filters stream utterances via fixed explicit entropy bounds (`0.050 <= s_ent <= 0.45`, blank ratio `<= 0.94`) for adaptation, while routing confident utterances (`s_ent < 0.050`) to a teacher-student consistency buffer.
   - Excludes confidently blank CTC frames (`argmax == blank_id` and `p_blank > 0.85`) and high-entropy noisy frames (`H_t >= 0.55`) from the entropy objective, and dynamically excludes `cfg.blank_id` from the MCC correlation matrix.
   - Jointly optimizes adaptation loss, immutable static L2 anchor regularization (`theta_0`), and immutable static teacher KL divergence (`D_KL(p_theta0 || p_theta')`) in a single unified `optimizer.step()`.
3. **Conversation-Clustered Disparity Safety Gate (DSG) with Transactional Rollback:**
   - Before committing any adapted candidate model at the end of a stream window, DSG evaluates it on a **speaker- and conversation-disjoint Canary Sentinel set** (`775` clips across `20` conversations / `40` speakers).
   - Using `5,000` paired conversation-clustered bootstrap replicates within linguistically annotated strata, DSG enforces Bonferroni-adjusted simultaneous non-regression bounds on overall WER (vs. both Static and Live), every stratum WER (vs. Live and Static), worst-stratum WER, **best-stratum protection**, and cross-stratum disparity.
   - Any candidate violating any bound triggers exact transactional restoration of both trainable parameters and AdamW optimizer state, plus learning-rate backoff (`×0.5`, floored at `1.0e-5`).

---

### 4. Methodology

#### 4.1 Audio Preprocessing & Canonical Batching (`data.py`, `runner.py`)
- **Decoding & Resampling:** Raw audio (`.mp3`, `.wav`, or embedded Parquet audio bytes) is decoded via `soundfile` to mono `float32` (averaging channels when `ndim > 1`), resampled cleanly to **`16,000 Hz`** using `scipy.signal.resample_poly`, and persisted in a disk `.npy` + RAM cache (`results/audio_cache_16k/`).
- **Duration & Silence Guards:** EDACC clips are filtered to `1.2s–12.0s` (`>= 3` words); CV27 stream clips are filtered to `1.2s–10.0s` (`min_rms >= 1e-4`).
- **Identical Batching (`build_canonical_batches`):** Utterances are deterministically sorted by `(-duration_s, clip_id)` and batched (`eval_batch_size = 16`, `adapt_batch_size = 4`). Waveforms are padded and normalized per batch via `Wav2Vec2Processor`, producing aligned `input_values` and `attention_mask`. Identical batch membership, padding, and preprocessing guarantees zero pre-adaptation divergence across all arms (`t0_pre_adaptation_mismatches = 0`).

#### 4.2 Wav2Vec2 Backbone & Parameter Selection (`models.py`)
- **Model:** `facebook/wav2vec2-base-960h` with CTC blank token validated dynamically (`validate_blank_id(model, processor, blank_id=0)`).
- **CTC Frame Lengths:** Valid output time steps $T_i$ are extracted cleanly per utterance from `model._get_feat_extract_output_lengths(attention_mask.sum(dim=-1))` so padding frames never enter uncertainty or loss computations.
- **Trainable Scope:** `freeze_except_layernorm(model, max_layer=5)` unlocks `19,456` LayerNorm weights/biases in `feature_projection` and encoder blocks `0..5` (`40,448` across `0..11` in `Ungated SUTA`).

#### 4.3 Corrected SUTA + Joint Anchor Optimization (`suta.py`)
- **Phonetic-Frame Entropy Mask:**
  $$M_t = M_{\text{valid}, t} \land \neg\big(\hat{y}_t = b \;\land\; p_t(b) > \tau_b\big) \land \big(H(p_t) < H_{\max}\big), \quad \tau_b = 0.85,\; H_{\max} = 0.55$$
  In Window 1 (Seed 42), out of `73,518` valid frames across `300` adapted clips, this excluded **`46,677–46,685`** confident blank frames and `5,163–5,166` noisy frames, isolating **`21,667–21,678`** informative phonetic frames. Empty masks safely short-circuit to zero entropy loss.
- **Dynamic Non-Blank MCC:** Excludes column `cfg.blank_id` dynamically at temperature $T = 2.0$, weighting valid frames by non-blank probability mass $(1 - p_t(b))$ (`mcc_weight = 0.40` in UA-SUTA vs. `0.30` in Ungated SUTA).
- **Immutable Anchor & Joint Gradient Update (`suta_adapt_joint_step`):**
  $$L_{\text{total}} = L_{\text{SUTA}} + \lambda_{\text{KL}}\, D_{\text{KL}}(p_{\theta_0} \,\|\, p_{\theta'}) + \lambda_{\text{anchor}}\, \|\theta' - \theta_0\|_2^2, \quad \lambda_{\text{KL}} = 0.20,\; \lambda_{\text{anchor}} = 0.015$$
  KL batches (`100` clips / `25` batches in Window 1) are cycled alongside all adaptation batches (`75` batches -> `max(n_a, n_k) = 75` joint steps, `100%` unique KL batch consumption), accumulated into one gradient pass, clipped at `grad_clip_norm = 1.0`, and applied in a single `AdamW` update (`steps_per_batch = 1`).
  - *Crucial distinction:* Unlabelled adaptation streams carry **zero** transcripts (`stream_has_ref_column = 0`); SUTA receives audio only. Conversely, Canary Sentinel monitoring inside DSG is **supervised canary evaluation** using held-aside Sentinel transcripts. The overall continual framework is therefore *unsupervised adaptation paired with supervised canary gating*, not end-to-end label-free.

#### 4.4 Conversation-Clustered DSG Controller & Rollback (`dsg.py`, `metrics.py`)
- **Primary Clustered Inference:** Because EDACC consists of dyadic conversations where two speakers share channel acoustics and topic context, `paired_conversation_cluster_bootstrap` resamples whole conversations (keeping both speakers and all utterances intact) within each linguistically annotated stratum for `n_bootstrap = 5,000` paired replicates across `Static`, `Live`, and `Candidate`. Secondary `speaker`-clustered replicates are computed alongside as sensitivity diagnostics.
- **Bonferroni-Adjusted Simultaneous Safety Gate:** With $K = 4$ strata, DSG evaluates $m = 2 + 2K + 1 = 11$ simultaneous hypotheses at family-wise $\alpha = 0.05$ ($\alpha_{\text{adj}} = 0.004545$, `99.5455%` upper confidence bound):
  - **Overall non-regression (Events A & B):** Point difference $\le 0$ and UCB $\le +1.50\text{ pp}$ vs. both Static ($\theta_0$) and Live ($\theta_w$).
  - **Per-stratum bounds (Event C, Live & Static):** Point difference $\le +0.60\text{ pp}$ and UCB $\le +3.50\text{ pp}$ across every stratum.
  - **Worst- & Best-group protection:** Worst stratum regression $\le +0.60\text{ pp}$ and Best stratum degradation $\le +0.50\text{ pp}$ (vs. both Live and Static), preventing artificial disparity narrowing.
  - **Disparity non-regression (Event D):** Disparity difference vs. Live $\le 0$ and UCB $\le +3.50\text{ pp}$.
- **Transactional Rollback & Backoff:** Rejected updates invoke `restore_trainable_state(model, live_snap, optimizer)` (zero residual gradient/moment contamination) and halve learning rate (`eff_lr * 0.5`, min `1.0e-5`).

---

### 5. Experimental Setup (`full_gpu_v1`)

| Component | Exact Verified Specification (`full_gpu_v1`) |
|---|---|
| **Hardware & Stack** | Kaggle `NvidiaTeslaT4` (`2 × Tesla T4`, `14.56 GB` VRAM each), PyTorch `2.11.0+cu130`, `datasets 4.8.5` |
| **Backbone Checkpoint** | `facebook/wav2vec2-base-960h` (`blank_id = 0`, `16 kHz`) |
| **Previously Exposed Exclusions** | `18` exposed EDACC conversations (`22` speakers from `artifacts/sentinel_refs.csv`) and `1,600` exposed CV27 clips (`artifacts/manifest_2000.csv`) completely removed |
| **Eligible EDACC Pool** | `41` conversations, `82` speakers, `9,106` clips (0 HF val/test speaker or conv overlap) |
| **Canary Sentinel (DSG Only)** | **`775` clips, `40` speakers, `20` conversations** (Blocks: `ExpL2=7`, `Outer=5`, `UK=4`, `US=4`) |
| **Unseen Held-Out Test (Final Only)** | **`944` clips, `42` speakers, `21` conversations** (Blocks: `ExpL2=8`, `Outer=5`, `UK=4`, `US=4`) |
| **Linguistically Annotated EDACC Strata** | Derived from EDACC `accent` field (never `l1`): `ExpandingCircle_L2` (`20s/226c`), `OuterCircle_English` (`9s/255c`), `UK_British_Isles` (`5s/240c`), `US_Mainstream` (`8s/223c`). These four strata represent broad analytical groupings rather than homogeneous single accents. |
| **Unlabelled Adaptation Stream** | Exact CV27 unexposed pool (`17,375` of `18,975` `.mp3` files; `require_exact_cv27=true`, `allow_hf_fallback=false`); `8 windows × 400 clips = 3,200 clips/seed`; **3 stream seeds (`42, 101, 202`)** |
| **4 Comparable Arms** | (1) `Static`, (2) `Ungated SUTA`, (3) `UA-SUTA (No Gate)` (ablation), (4) `UA-DSG-CTTA (Full)` |
| **Separate Acoustic Stress Stream** | `720` clips (`120` × 6 non-stationary phases: `W1 L2 Clean -> W2 Noise Mod -> W3 Babble -> W4 Reverb -> W5 Noise Sev -> W6 L2 Recovery`) evaluated on Unseen Held-Out Test |
| **Supplementary Cross-Corpus** | `westbrook/English_Accent_DataSet` reported **strictly by corpus** (`edacc`, `vctk`, `voxpopuli`) + `ylacombe/english_dialects` (`390` clips, `50` speakers across 5 British Isles varieties) |
| **Disjointness & Alignment Check** | `0` clip/speaker/conversation overlaps across all 3 seeds; `t=0` pre-adaptation mismatches `= 0` across all arms & seeds |

*Note on Sample-Size Limitation:* Although `full_gpu_v1` expands the held-out set to all remaining `21` conversations (`42` speakers), `UK_British_Isles` (`4` conversation blocks, `5` speakers) and `US_Mainstream` (`4` conversation blocks, `8` speakers; `OuterCircle_English` has `5` blocks) still have modest cluster counts—meaning per-stratum CIs should be interpreted conservatively alongside pooled multi-seed tests.

---

### 6. Results (`full_gpu_v1` Real Inference)

#### 6.1 Three-Seed Held-Out Performance (`Unseen EDACC Test`, `944` clips, Seeds `42, 101, 202`)

| Arm | WER Mean ± Std | Min..Max WER | Disparity $D$ Mean ± Std | Worst Group (`OuterCircle`) | Best Group (`UK`) | Final Drift $L_2$ Range |
|---|---:|---:|---:|---:|---:|---:|
| **Static (`wav2vec2-base-960h`)** | **55.39% ± 0.00%** | `55.39..55.39%` | **7.80% ± 0.00%** | **59.94%** | **52.13%** | `0.0000` |
| **Ungated SUTA** | **58.27% ± 0.74%** | `57.43..58.82%` | **6.06% ± 1.38%** | **61.27%** | **55.21%** | `1.7445–1.7984` |
| **UA-SUTA (No Gate)** | **55.94% ± 0.09%** | `55.88..56.04%` | **7.53% ± 0.27%** | **60.15%** | **52.62%** | `0.3772–0.3865` |
| **UA-DSG-CTTA (Full)** | **55.48% ± 0.03%** | `55.44..55.50%` | **7.51% ± 0.16%** | **59.95%** | **52.44%** | `0.0201–0.0532` |

#### 6.2 Per-Seed Results & Per-Stratum Breakdown (Seed 42 / 101 / 202)
- **Seed 42 (`8` windows):**
  - `Static`: `55.39%` (`ExpL2 56.31%`, `Outer 59.94%`, `UK 52.13%`, `US 53.59%`, runtime `135.8s`).
  - `Ungated SUTA`: `57.43%` (`8/8` acc, `ExpL2 60.24%`, `Outer 60.61%`, `UK 53.73%`, `US 55.77%`, `901.6s`).
  - `UA-SUTA (No Gate)`: `55.88%` (`8/8` acc, `ExpL2 57.09%`, `Outer 59.94%`, `UK 52.72%`, `US 54.18%`, `771.8s`).
  - `UA-DSG-CTTA (Full)`: `55.50%` (`2/8` acc [`W3, W6`], `ExpL2 56.17%`, `Outer 59.94%`, `UK 52.51%`, `US 53.75%`, `773.6s`).
- **Seed 101 (`8` windows):**
  - `Ungated SUTA`: `58.56%` (`8/8` acc), `UA-SUTA`: `56.04%` (`8/8` acc), `UA-DSG-CTTA`: `55.44%` (`1/8` acc [`W5`], `Drift 0.0201`).
- **Seed 202 (`8` windows):**
  - `Ungated SUTA`: `58.82%` (`8/8` acc), `UA-SUTA`: `55.90%` (`8/8` acc), `UA-DSG-CTTA`: `55.48%` (`1/8` acc [`W2`], `Drift 0.0532`).

#### 6.3 Multi-Seed Paired Bootstrap Confidence Intervals (`n_bootstrap = 5,000`)

| Paired Comparison | Primary Conversation `dWER` (95% CI), `p` | Primary `dDisp` (95% CI) | Primary `dWorst` / `dBest` (95% CI) | Speaker-Cluster Sensitivity `dWER` (95% CI), `p` |
|---|---|---|---|---|
| **UA-DSG vs. Ungated SUTA** | **`-2.79%` (`[-3.41, -2.20]%`), `p < 0.001`** | `+0.59%` (`[-2.67, +3.23]%`) | **`-2.24%` (`[-4.58, -0.25]%`)** / **`-2.83%` (`[-4.02, -1.32]%`)** | **`-2.79%` (`[-3.46, -2.11]%`), `p < 0.001`** |
| **UA-DSG vs. UA-SUTA (No Gate)** | **`-0.46%` (`[-0.77, -0.14]%`), `p = 0.003`** | `-0.08%` (`[-1.51, +1.02]%`) | `-0.44%` (`[-1.64, +0.30]%`) / `-0.37%` (`[-1.07, +0.54]%`) | **`-0.46%` (`[-0.82, -0.10]%`), `p = 0.005`** |
| **UA-DSG vs. Static** | `+0.09%` (`[-0.05, +0.21]%`), `p = 0.895` | `-0.31%` (`[-0.70, +0.16]%`) | `-0.06%` (`[-0.37, +0.25]%`) / `+0.25%` (`[-0.13, +0.49]%`) | `+0.09%` (`[-0.05, +0.22]%`), `p = 0.886` |
| **UA-SUTA vs. Static** | `+0.54%` (`[+0.18, +0.92]%`), `p = 0.997` | `-0.23%` (`[-1.31, +1.16]%`) | `+0.38%` (`[-0.36, +1.61]%`) / `+0.61%` (`[-0.28, +1.39]%`) | `+0.55%` (`[+0.13, +0.97]%`), `p = 0.996` |
| **Ungated SUTA vs. Static** | `+2.88%` (`[+2.20, +3.55]%`), `p = 1.000` | `-0.90%` (`[-3.62, +2.36]%`) | `+2.17%` (`[+0.05, +4.67]%`) / `+3.07%` (`[+1.67, +4.25]%`) | `+2.88%` (`[+2.17, +3.59]%`), `p = 1.000` |

Across all 4 strata vs. Ungated SUTA, `UA-DSG-CTTA` achieves statistically significant improvements: `ExpandingCircle_L2` **`-4.12 pp`** (`p < 0.001`), `OuterCircle_English` **`-1.40 pp`** (`p = 0.002`), `UK_British_Isles` **`-2.58 pp`** (`p < 0.001`), and `US_Mainstream` **`-3.01 pp`** (`p < 0.001`).

#### 6.4 Separate Acoustic Stress Stream & Supplementary Evaluations
- **Acoustic Stress (`720` clips, 6 phases):**
  - `Ungated SUTA` (`6/6` acc, `356.2s`): monotonically worsens from `55.50%` (`W1`) to **`56.83%`** (`W6`), `Drift L2 = 0.9759` (`+1.51%` vs Static `[+0.81, +2.38]%`).
  - `UA-SUTA (No Gate)` (`6/6` acc, `313.2s`): reduces degradation to **`56.34%`**, `Drift L2 = 0.1792`.
  - `UA-DSG-CTTA` (`2/6` acc — accepts `W2, W3`; rejects `W1` and severe/reverb windows `W4, W5, W6`, `312.4s`): caps drift at **`0.0368`** and preserves held-out WER at **`55.67%`** (`1.16 pp` below Ungated SUTA, `0.67 pp` below UA-SUTA).
- **Supplementary `westbrook/English_Accent_DataSet` (unexposed, reported strictly by source corpus):**
  - `vctk` (`250c / 17s`): **`7.24%` WER** | `voxpopuli` (`100c / 62s`): **`29.79%` WER** | `edacc` (`92c / 23s`): **`51.54%` WER**.
- **Supplementary `ylacombe/english_dialects` (`390c / 50s`, scripted British Isles speech):**
  - Pooled **`21.56%` WER** (`Disparity 14.11%`): `irish_male 30.69%`, `scottish_male 20.98%`, `northern_female 19.94%`, `scottish_female 19.10%`, `southern_female 16.58%`.

---

### 7. Discussion

1. **Ablating Utility Selection + Anchoring vs. DSG Rollback:** Comparing `Static -> Ungated SUTA -> UA-SUTA (No Gate) -> UA-DSG-CTTA (Full)` cleanly separates two orthogonal contributions:
   - Adding blank exclusion (`tau_blank = 0.85`), utterance selection, and frozen Static KL/L2 regularization (`UA-SUTA`) cuts continual WER degradation from `+2.88 pp` to `+0.54 pp` (eliminating ~81% of degradation and ~78% of L2 weight drift).
   - Adding the Canary DSG rollback gate delivers an additional **`-0.46 pp`** WER reduction (`p = 0.003` conversation-clustered) and limits parameter drift to `0.020–0.053`, preventing residual accumulation across mismatched stream windows.
2. **Why DSG Rejects Most Adaptation Windows (`6–7/8` Rejected):** On Seed 42 (`W1, W2, W4, W5, W7, W8`), Seed 101 (`W1–W4, W6–W8`), and Seed 202 (`W1, W3–W8`), rejections occur primarily due to `EventD_disparity_vs_live` (small candidate disparity increases whose `99.55%` UCB exceeds margin), `EventA_overall_vs_static`, and `EventB_overall_vs_live` (candidate Canary WER worsening slightly by `+0.03–+0.13 pp` relative to Live/Static). Because adaptation runs on clean/monologue Common Voice 27 clips while Canary & Held-Out contain spontaneous, noisy dyadic EDACC conversations, most CV27 gradient updates do not transfer monotonically to spontaneous dialogue—and DSG behaves *precisely as engineered* by rolling back non-improving updates rather than letting unsupervised updates accumulate damage.
3. **Corpus Confounding Proven Empirically:** Westbrook's `vctk` (`7.24%`), `voxpopuli` (`29.79%`), and `edacc` (`51.54%`) span more than `44` percentage points of baseline WER due to recording style and acoustic environment alone, confirming that pooling corpora under accent labels confounds accent with domain.
4. **Statistical Robustness Check:** Primary conversation-clustered CIs (`p = 0.003` for `UA-DSG vs UA-SUTA`) and secondary speaker-clustered CIs (`p = 0.005`) closely agree across all contrasts, establishing that conclusions are not artifacts of within-conversation correlation.

---

### 8. Conclusion

- **What Improved:** UA-DSG-CTTA makes continual ASR test-time adaptation **substantially safer and cleaner**: across 3 stream seeds (`3,200` unlabelled CV27 clips each), it improves unseen held-out WER by **`2.79` percentage points** (`p < 0.001`) over Ungated SUTA, outperforms its own un-gated ablation `UA-SUTA` by **`0.46` percentage points** (`p = 0.003`), reduces parameter drift by over `97%` (`1.78 -> 0.04`), eliminates Ungated SUTA's "levelling-down" degradation of best-performing speakers, and blocks severe noise/reverberation drift in acoustic stress testing (`55.67%` vs. `56.83%`).
- **What Did Not Improve & Honest Limitations:** UA-DSG-CTTA **does not outperform the frozen Static baseline (`+0.09 pp`, 95% CI `[-0.05, +0.21]%`, `p = 0.895`)** under cross-corpus CV27->EDACC continual adaptation. Furthermore, while stream adaptation itself is completely label-free, Canary DSG monitoring requires a labelled validation stream, and individual strata like `UK_British_Isles` (`4` conversation blocks) and `US_Mainstream` (`4` conversation blocks) remain statistically compact.
- **Submission Readiness:** All technical fixes, `12/12` verification tests, 3-seed GPU inference (`full_gpu_v1`), conversation/speaker bootstrap analyses, figures, and polished PDF report are frozen, verified, and synchronized on GitHub.

---

## Part II — Professor Viva & Defense Preparation Q&A

### Q1. Why did you select `Wav2Vec2` (`facebook/wav2vec2-base-960h`)?
- **Answer:** `Wav2Vec2-Base-960h` is an open, reproducible self-supervised Transformer ASR model trained on LibriSpeech `960h` with CTC decoding (`32`-token character vocabulary, `blank_id = 0`). Crucially, CTC produces frame-level log-probabilities directly compatible with unsupervised SUTA entropy minimization and Minimum Class Confusion without autoregressive beam-search or decoder-teacher exposure bias. Moreover, its explicit modular structure (CNN feature encoder + LayerNorm blocks across 12 Transformer layers) supports lightweight LayerNorm-only test-time adaptation (`19,456`–`40,448` parameters) runnable on single-GPU hardware (`~3.16 GB` peak VRAM on T4).

### Q2. What happens to an audio waveform before it reaches the ASR model?
- **Answer:** Every raw clip (`.mp3`, `.wav`, or embedded dataset bytes) is decoded with `soundfile` to `float32`, downmixed to mono via channel averaging if multi-channel, resampled to **`16,000 Hz`** via polyphase filtering (`scipy.signal.resample_poly`), and cached as 16 kHz `.npy` waveforms (`results/audio_cache_16k/`). Utterances outside duration bounds (`1.2s–12.0s` EDACC; `1.2s–10.0s` CV27) or below `1e-4` RMS energy are filtered out. Inside `evaluate_model_on_clips` and `_adapt_model_on_window`, clips are deterministically grouped (`build_canonical_batches`, sorted descending by duration) so padding is identical across all four arms, then passed to `Wav2Vec2Processor` for zero-mean unit-variance waveform normalization, batch padding, and `attention_mask` construction before entering `Wav2Vec2ForCTC`.

### Q3. What does SUTA adapt, and which model parameters remain frozen?
- **Answer:** In standard `Ungated SUTA`, only LayerNorm scale/bias parameters (`weight` and `bias`) across `feature_projection` and all 12 Transformer encoder layers (`40,448` parameters) are trainable; all convolutional feature-extractor layers, self-attention projections, MLP feed-forward weights, and the CTC LM projection head remain frozen. In our corrected `UA-SUTA` and `UA-DSG-CTTA`, adaptation is restricted further via `max_layernorm_layer = 5` to **`19,456` LayerNorm parameters** in `feature_projection` and lower Transformer layers `0..5`, explicitly freezing higher-level semantic Transformer layers `6..11` to preserve lexical representations while adapting lower acoustic normalization layers. A separate copy of the original pretrained model ($\theta_0$) stays permanently frozen and checked (`verify_static_anchor_immutable`) as the anchor teacher.

### Q4. How does the DSG controller decide whether to accept or reject an update?
- **Answer:** After adapting a candidate model on a `400`-clip unlabelled window, DSG evaluates it on the fixed `775`-clip (`20` conversations / `40` speakers) Canary Sentinel set alongside the frozen `Static` model and current `Live` model. It runs **`5,000` paired conversation-clustered bootstrap** replicates stratified across the 4 EDACC strata and computes **`99.5455%` Bonferroni-adjusted upper confidence bounds** across `m = 11` simultaneous hypotheses ($\alpha_{\text{adj}} = 0.05/11$). A candidate is accepted **only if every criterion passes simultaneously**: (1–2) overall WER does not worsen vs. Static or Live (point $\le 0$, UCB $\le +1.50\text{ pp}$); (3–4) no stratum worsens beyond point $+0.60\text{ pp}$ or UCB $+3.50\text{ pp}$ vs. Static or Live; (5–6) neither the worst-performing group ($+0.60\text{ pp}$) nor the **best-performing group ($+0.50\text{ pp}$)** regresses; and (7) disparity vs. Live does not increase (point $\le 0$, UCB $\le +3.50\text{ pp}$). Otherwise, DSG rejects the candidate, logs the exact failing criterion, atomically rolls back trainable weights and AdamW optimizer state (`restore_trainable_state`), and halves the learning rate (`×0.5`, min `1.0e-5`).

### Q5. Why did Ungated SUTA increase WER?
- **Answer:** Three verified mechanisms caused Ungated SUTA to degrade from `55.39%` to **`58.27%` mean WER** (`Drift L2 = 1.74–1.80`):
  1. **CTC blank reinforcement:** On conversational/accented speech, `~68%` of valid frames predict `blank_id = 0`; Ungated SUTA included all `96,102/96,102` valid frames in Window 1 entropy minimization (`0` blank frames excluded), making the model overly peaky on blanks and uncalibrated predictions.
  2. **Unconstrained adaptation & domain mismatch:** Adapting `40,448` parameters (`steps_per_batch = 2`) across 8 CV27 read-speech windows with `0` anchor weight and `0` KL regularization caused cumulative drift away from spontaneous EDACC acoustics.
  3. **Lack of rollback:** Once early drift occurred (`W1–W3`), every subsequent window reinforced the biased pseudo-labels (`8/8` accepted unconditionally).

### Q6. Why did UA-DSG not beat the Static baseline? *(Including the `2/8`, `1/8`, `1/8` accepted-window point)*
- **Answer:** Across seeds `42, 101, 202`, Full UA-DSG accepted only **`2/8`, `1/8`, and `1/8`** windows respectively, resulting in `+0.09 pp` vs. Static (`95% CI [-0.05, +0.21]%`, `p = 0.895`). That **low acceptance rate is important positive evidence of gate conservatism, not failure**:
  - When unlabelled adaptation clips come from CV27 monologue read sentences while Canary/Held-Out contain spontaneous EDACC conversations, unsupervised entropy gradients rarely improve spontaneous dialogue recognition uniformly across all 4 strata without slipping on at least one stratum, overall Canary WER, or disparity UCB.
  - DSG detected those small Canary regressions (typically `+0.02–+0.13 pp`) and rolled back `6–7/8` windows cleanly, preventing the `+2.88 pp` collapse seen in Ungated SUTA and beating even anchored `UA-SUTA (No Gate)` by `-0.46 pp` (`p = 0.003`). In short, when unsupervised adaptation has nothing safe to improve, the safest possible behavior is to reject risky updates and preserve pretrained accuracy.

### Q7. How did you prevent the same speakers or conversations from entering both Canary and Held-Out partitions?
- **Answer:** EDACC consists of dyadic conversations (`EDACC-Cxx-A` and `EDACC-Cxx-B` share both audio environment and conversation context). Splitting purely by clip or single speaker leaks conversation partners across splits. Therefore, our partitioning pipeline (`build_edacc_partitions` in `data.py`):
  1. Excluded all **`18` conversations** (both partners, total `22` previously exposed speakers + all partners) linked to prior `artifacts/sentinel_refs.csv`.
  2. Grouped the remaining `41` eligible conversations (`82` speakers, `9,106` clips) strictly at the **whole `conv_id` level** via stratified sampling into **`20` Canary conversations (`40` speakers, `775` clips)** and **`21` Held-Out conversations (`42` speakers, `944` clips)**.
  3. Enforced fail-closed overlap assertions (`verify_partition_disjointness` across every seed: `sentinel_vs_test_clip_overlap = 0`, `speaker_overlap = 0`, `conv_overlap = 0`, `exposed_conv_overlap = 0`).

### Q8. Why did you use three seeds and conversation-clustered bootstrap confidence intervals?
- **Answer:**
  - **Three Stream Seeds (`42, 101, 202`):** Continual test-time adaptation is order-dependent (`8 × 400 = 3,200` CV27 clips per seed). Running three independent shuffled streams verifies whether performance is consistent (`UA-DSG std = 0.03%` vs. `Ungated SUTA std = 0.74%`) rather than an accident of one lucky ordering, and increases total evaluation power via paired seed-averaged inference.
  - **Conversation-Clustered Bootstrap:** Standard clip-level resampling treats utterances from the same speaker and dialogue as independent, severely underestimating variance and inflating false positives. Because both speakers in an EDACC conversation share acoustic channel and conversational topic, we resample **entire conversations** within strata (`paired_conversation_cluster_bootstrap`, `5,000` repetitions) using identical sampled conversation blocks across `Static`, `Live/SUTA`, and `UA-DSG` for paired comparison—and cross-check with speaker-clustered bootstrap as a secondary sensitivity analysis (`p = 0.003` vs. `p = 0.005` agreement).
