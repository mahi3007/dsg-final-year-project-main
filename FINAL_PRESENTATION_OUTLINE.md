# UA-DSG-CTTA — Final Project Presentation Deck (`full_gpu_v1`)

**Slide-by-Slide Script & Visual Reference Guide (12 Slides)**

---

### Slide 1 — Title & Motivation
- **Title:** Disparity-Safeguarded Continual Test-Time Adaptation (UA-DSG-CTTA) for Accented Speech Recognition
- **Subtitle:** Preventing Continual Degradation Without Levelling Down Speaker Subgroups (`full_gpu_v1` Verified Evaluation)
- **Speaker Notes:** Deployed ASR models (`Wav2Vec2-Base-960h`) struggle under spontaneous conversational speech and accent diversity. Continual unsupervised adaptation promises adaptation without test labels—but left unguarded, it drifts and harms recognition.

---

### Slide 2 — Problem Statement: Accuracy & Disparity Under Shift
- Two linked failure modes of frozen `facebook/wav2vec2-base-960h` on unseen conversational EDACC (`944` clips, `42` speakers, `21` dyadic conversations):
  - High conversational baseline WER: **`55.39%`**.
  - `7.80 pp` cross-stratum disparity across linguistically annotated EDACC strata (`59.94%` on `OuterCircle_English` vs. `52.13%` on `UK_British_Isles`).
- **Key Pitfall in Naïve Disparity Metrics:** Decreasing $|WER_{\max} - WER_{\min}|$ is harmful if achieved by worsening the best-performing stratum rather than helping the worst.

---

### Slide 3 — Existing Baselines & Why Ungated SUTA Fails
- **Static ASR Baseline:** Frozen weights -> safe (`0` drift), unadaptive.
- **Ungated SUTA Baseline (`40,448` LayerNorm params, `8/8` windows):**
  - Minimizes entropy across ALL valid frames (`96,102/96,102` frames in Seed 42 W1), reinforcing confident CTC blank predictions (`~68%` blank frames).
  - Unanchored weights drift monotonically (`L2 = 1.74–1.80`).
  - **Empirical Failure on GPU (`3` seeds):** Overall WER degrades to **`58.27% ± 0.74%`** (`+2.88 pp` worse than Static, `p < 0.001`). Disparity narrows (`7.80% -> 6.06%`) solely via **"levelling down"** (`UK` worsens `+3.08 pp`, `OuterCircle` worsens `+1.33 pp`).

---

### Slide 4 — System Architecture: UA-DSG-CTTA
- **Stage 1 — Selective LayerNorm Scope:** Adapt only lower encoder & `feature_projection` LayerNorms (`layers 0..5`, **`19,456` params**), freezing upper semantic blocks (`6..11`) and LM head.
- **Stage 2 — Utility-Aware Anchored SUTA (`UA-SUTA`):**
  - Fixed explicit utterance filtering (`0.05 <= s_ent <= 0.45`, blank ratio `<= 0.94`).
  - Exclude confident CTC blank frames (`pred == 0` & `p_blank > 0.85`) and high-entropy frames (`H_t >= 0.55`).
  - Dynamic non-blank MCC (`cfg.blank_id` excluded cleanly).
  - Joint gradient step with frozen Static $\theta_0$ L2 anchor (`lambda = 0.015`) + immutable Static teacher KL (`lambda = 0.20`).
- **Stage 3 — Disparity Safety Gate (DSG) & Rollback:** Evaluate candidate on disjoint Canary Sentinel (`775` clips / `20` convs / `40` spks) via `5,000` paired conversation-clustered bootstrap replicates (`99.5455%` Bonferroni UCB). Reject -> exact model + AdamW restore & LR halving (`×0.5`).

---

### Slide 5 — Methodology & Strict Leakage Prevention
- **Zero-Overlap Three-Partition Design:**
  - Removed all **`18`** previously exposed EDACC conversations (`22` speakers).
  - Remaining **`41` eligible conversations (`82` speakers, `9,106` clips)** split **strictly by whole conversation (`conv_id`)** so dyadic partners never cross partitions:
    - **Canary Sentinel (DSG monitoring only):** `20` convs, `40` spks, `775` clips.
    - **Unseen Held-Out Test (Final reporting only):** `21` convs, `42` spks, `944` clips.
  - **Unlabelled Stream (`CV27` unexposed):** `17,375` `.mp3` clips; `8 × 400 = 3,200` clips per seed (`42, 101, 202`). **Zero reference transcripts passed to SUTA.**
  - **Exact Parity Verified:** `0` overlaps and `0` pre-adaptation (`t=0`) prediction mismatches across all 4 arms and 3 seeds.
- *Disclosure:* Stream adaptation is unsupervised; DSG Sentinel gating uses supervised Canary monitoring.

---

### Slide 6 — Corpus Confounding Control (`Westbrook` & `English Dialects`)
- Show Table 6 from `UA_DSG_CTTA_full_gpu_v1_Report.pdf`:
  - `westbrook/English_Accent_DataSet` reported **strictly by source corpus**:
    - `vctk` (studio read): **`7.24%` WER** (`250` clips, `17` spks)
    - `voxpopuli` (parliamentary): **`29.79%` WER** (`100` clips, `62` spks)
    - `edacc` (spontaneous dialogue): **`51.54%` WER** (`92` clips, `23` spks)
  - `ylacombe/english_dialects` (scripted British Isles): **`21.56%`** overall (`50` spks, `390` clips).
- **Takeaway:** Reporting per source avoids confounding accent with recording domain (`44 pp` spread!).

---

### Slide 7 — Primary Held-Out Results (`3` Stream Seeds on Kaggle Dual T4)
- Present Multi-Seed Held-Out Table:
  - **Static:** `55.39% ± 0.00%` | Disp `7.80%` | Drift `0.0000`
  - **Ungated SUTA:** `58.27% ± 0.74%` | Disp `6.06%` | Drift `1.74–1.80`
  - **UA-SUTA (No Gate):** `55.94% ± 0.09%` | Disp `7.53%` | Drift `0.38–0.39`
  - **UA-DSG-CTTA (Full):** **`55.48% ± 0.03%`** | Disp **`7.51%`** | Drift **`0.020–0.053`**
- *Insert figure:* `results/full_gpu_v1/fig_heldout_comparison.png`

---

### Slide 8 — Statistical Evidence: Conversation-Clustered vs. Speaker Sensitivity CIs
- **Paired Conversation-Clustered 95% CIs (`n_bootstrap = 5,000`):**
  - `UA-DSG vs. Ungated SUTA`: **`-2.79%` (`[-3.41, -2.20]%`), `p < 0.001`** (improves every stratum: `ExpL2 -4.12 pp`, `Outer -1.40 pp`, `UK -2.58 pp`, `US -3.01 pp`).
  - `UA-DSG vs. UA-SUTA (No Gate)`: **`-0.46%` (`[-0.77, -0.14]%`), `p = 0.003`** (isolates genuine DSG gate benefit!).
  - `UA-DSG vs. Static`: **`+0.09%` (`[-0.05, +0.21]%`), `p = 0.895`** (statistically indistinguishable from frozen baseline).
- **Sensitivity Check:** Speaker-clustered CIs yield identical significance (`-2.79%`, `p < 0.001`; `-0.46%`, `p = 0.005`).

---

### Slide 9 — Acoustic Stress Stream (`720` Clips, 6 Non-Stationary Phases)
- *Insert figure:* `results/full_gpu_v1/fig_stress_trajectory.png`
- Show trajectory: `W1 Clean -> W2 Noise Mod -> W3 Babble -> W4 Reverb -> W5 Noise Sev -> W6 Recovery`:
  - `Ungated SUTA`: drifts continually (`55.50% -> 56.83%`, `Drift L2 = 0.9759`).
  - `UA-SUTA (No Gate)`: dampened drift (`56.34%`, `Drift L2 = 0.1792`).
  - **`UA-DSG-CTTA`**: accepts early mild adaptation (`W2, W3`), then **rejects W4 Reverb, W5 Severe Noise, and W6**, freezing drift at **`0.0368`** and holding WER at **`55.67%`**.

---

### Slide 10 — Why Only `2/8`, `1/8`, `1/8` Accepted Windows Is a Key Positive Finding
- **Conservatism by Design:**
  - Common Voice 27 monologue stream -> spontaneous EDACC dialogue creates mild negative transfer.
  - DSG rejected `6/8` (Seed 42) and `7/8` (Seeds 101, 202) windows whenever `EventD_disparity_vs_live`, `EventA_overall_vs_static`, or `EventB_overall_vs_live` indicated non-improving candidates.
  - Accepting only `1–2` safe windows stabilized 3-seed std to **`0.03%`** (vs. `0.74%` for Ungated SUTA) and prevented cumulative harm.

---

### Slide 11 — Honest Limitations
1. No statistically significant WER gain over frozen `Static` (`+0.09 pp`, `p = 0.895`) under cross-corpus CV27->EDACC adaptation.
2. DSG requires a labelled Canary Sentinel validation stream (not fully label-free end-to-end).
3. Small conversation counts in `UK_British_Isles` (`4` held-out blocks, `5` speakers) and `US_Mainstream` (`4` held-out blocks, `8` speakers; `OuterCircle_English` `5` blocks).
4. Four EDACC strata aggregate broad accent groups (`by_raw_accent` details in `edacc_inventory.json`).

---

### Slide 12 — Summary & Conclusion
- Fixed real methodological bugs (blank-frame reinforcement, mutable static anchor, clip-level bootstrap, dyad leakage, corpus pooling).
- Demonstrated on Dual Tesla T4 across `3` seeds (`9,830s`): **UA-DSG-CTTA improves held-out WER by `2.79 pp` (`p < 0.001`) over Ungated SUTA and `0.46 pp` (`p = 0.003`) over UA-SUTA without the gate**, cuts parameter drift by `>97%`, and preserves accuracy under severe acoustic corruption—providing an honest, reproducible safety framework for continual ASR deployment.
