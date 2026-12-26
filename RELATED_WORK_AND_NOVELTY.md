# Related-Work Reproduction Matrix & Novelty Analysis (Phase 2 — Deliverable 1)

**Audit Scope:** Full-paper and official-source-code inspection (no abstract-only extrapolation) of **SUTA (Interspeech 2022)**, **CSUTA**, **DSUTA (EMNLP 2024)**, **AWMC (ASRU 2023 via DSUTA codebase)**, and **DMSUTA (EMNLP 2025)**, mapped directly against [`src/ua_dsg_ctta/suta.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/suta.py), [`src/ua_dsg_ctta/dsg.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/dsg.py), [`src/ua_dsg_ctta/models.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/models.py), [`src/ua_dsg_ctta/runner.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/runner.py), and [`configs/experiment.yaml`](file:///d:/dsg%20%20cta%20projet%20ctta/configs/experiment.yaml).

---

## 1. Search Log & Source Verification Ledger

| Method | Authors & Year | Venue / Identifier | Source Inspected Directly | Verification Status |
|---|---|---|---|---|
| **SUTA** | Lin, G.-T., Li, S.-W., & Lee, H.-y. (2022) | **Interspeech 2022**, pp. 2198–2202 · DOI: `10.21437/Interspeech.2022-600` (`arXiv:2203.14222`) | Full PDF + Official GitHub `DanielLin94144/Test-time-adaptation-ASR-SUTA` (`main.py`, `scripts/CH.sh`, `CV.sh`) | **Verified (Paper + Code)** |
| **DSUTA / CSUTA** | Lin, G.-T., Huang, W.-P., & Lee, H.-y. (2024) | **EMNLP 2024**, pp. 20003–20015 · `2024.emnlp-main.1116` (`arXiv:2406.11064`) | Full PDF + Official GitHub `hhhaaahhhaa/ASR-TTA` (`dsuta.py`, `dsuta_reset.py`, `system/suta.py`, `loss.py`, YAMLs) | **Verified (Paper + Code)** |
| **AWMC** | Lee, J.-H., Kim, D.-H., & Chang, J.-H. (2023) | **IEEE ASRU 2023**, pp. 1–8 | Re-implementation in `ASR-TTA/src/strategies/awmc.py` + `config/system/awmc.yaml` + DSUTA/DMSUTA comparisons *(original ASRU PDF not downloaded)* | **Code-verified via DSUTA re-impl.; primary PDF unread** |
| **DMSUTA** | Wang, Y. et al. (2025) | **EMNLP 2025**, pp. 21831–21841 · DOI: `10.18653/v1/2025.emnlp-main.1107` | Full ACL Anthology PDF *(no public GitHub repository linked in paper)* | **Verified (Paper only; no public code)** |
| **SGEM** | Kim, C. et al. (2023) | **Interspeech 2023**, pp. 3367–3371 | Search summary + DSUTA/DMSUTA baseline tables *(primary PDF/repo not downloaded)* | **Secondary summary only** |
| **AppTek Call-Center** | Beck, E. et al. (2026) | **Interspeech 2026**, pp. 7179–7183 · DOI: `10.21437/Interspeech.2026-2047` (`arXiv:2604.27543`) | Hugging Face dataset card (`README.md`), `score.py`, all 44 `.jsonl` metadata manifests | **Verified (Card + Metadata)** |

*Query Record (executed Dec 26, 2026):* Web & ACL/ISCA/GitHub lookups covering `"Listen, Adapt, Better WER" arxiv isca DOI github`, `"2024.emnlp-main.1116" OR "2406.11064" DSUTA github`, `"2025.emnlp-main.1107" DMSUTA github arxiv`, `"continual test-time adaptation" "automatic speech recognition" OR "accent" fairness 2024 2025 2026`, `"SGEM" OR "AWMC" OR "CEA" ASR`.

---

## 2. Exact Adaptation & Reset Mechanics Extracted from Full Sources

### 2.1 SUTA (Interspeech 2022)
- **Objective (Paper p. 2199 Eq. 1–4 + `main.py:30–44, 181–209`):**
  $$\mathcal{L}_{\text{SUTA}} = \alpha \mathcal{L}_{\text{em}} + (1 - \alpha)\mathcal{L}_{\text{mcc}}, \quad \alpha = 0.3,\; T = 2.5 \text{ (`scripts/CH.sh`, `CV.sh`)}$$
  - **EM blank exclusion:** Paper Sec. 2.2.1 explicitly excludes `argmax == blank_id` frames, and official code (`main.py:183–190` via `--non_blank`) masks **`predicted_ids != 0`** before `.mean()`, whereas `main.py:198` passes *all* frames including column `0` (`class_num=32`) into `mcc_loss` with optional entropy reweighting $w_i = 1 + \exp(-H_i)$ (`--reweight`).
- **Updated Parameters (`main.py:62–103`, `scripts/*.sh`):** `--train_feature` + default `train_LN=True`, meaning **LayerNorms + CNN `feature_extractor` + `feature_projection`** (`AdamW`, `lr = 2e-5`, `steps = 10` iterations per single utterance, batch size `1`).
- **Reset / Stream Assumption:** **`--episodic`** resets model weights *and* optimizer/scheduler state back to source checkpoint after **every single utterance** (`main.py:310–328`). Single-utterance, zero cross-sample memory, 100% label-free.
- **Evaluation Corpora:** Clean LibriSpeech + Gaussian noise ($\delta \in \{0.005, 0.01\}$), CHiME-3 `et05`, Common Voice (`En-June-22nd-2020`), TEDLIUM-v3 (`wav2vec2-base-960h`, greedy CTC, no LM). **No accent-group disparity analysis.**

### 2.2 CSUTA (Continual SUTA Baseline in DSUTA Paper)
- **Mechanics (`dsuta_emnlp2024.pdf` Sec. 4.2.2 & 4.3, `ASR-TTA/usage.sh`):** Identical $\mathcal{L}_{\text{suta}}$ (`non_blank: True`, `reweight: True`, `em_coef: 0.3`, `T=2.5`, `lr=2e-5`, `LN+Feat`) applied sequentially **without resetting weights**. Paper Sec. 4.3 explicitly sets `N = 1` step per utterance because higher `N` causes severe collapse.
- **Result in DSUTA / DMSUTA:** Catastrophic collapse on multi-domain streams (`MD-Long`: `100.3%` WER on DSUTA Table 2).

### 2.3 DSUTA (EMNLP 2024 — Fast-Slow + Dynamic Reset)
- **Fast-Slow Dual Track (`dsuta_emnlp2024.pdf` Eq. in Sec. 3.1, Alg. 1–2, `dsuta.py:28–78`):**
  - **Slow track ($\phi_t$):** Updates every $M = 5$ utterances via mini-batch gradient over buffer $\mathcal{B}$ of size $M$: $\phi_{t+1} = \text{Optimizer}(\phi_t, \frac{1}{M}\sum_{x\in\mathcal{B}} \mathcal{L}_{\text{suta}}(\phi_t, x))$ (`batch_size=1` gradient accumulation inside `suta_adapt_auto`).
  - **Fast track ($\hat{\phi}_t$):** Initialized at each utterance from $\phi_t$, adapted $N = 5$ or $10$ steps on $x_t$ alone for inference $\hat{y}_t = \hat{\phi}_t(x_t)$, then **discarded**.
- **Objective & Params (`config/system/suta.yaml`):** `em_coef=0.3`, `temp=2.5`, `non_blank=True`, `reweight=True`, `train_LN=True`, `train_feature=True`, `lr=2e-5`. *(Note: `src/system/suta.py:107–114` contains an `l2_coef` regularization term toward `init`, set to `0` in shipped configs.)*
- **Unsupervised Dynamic Reset (`dsuta_reset.py:120–216`, Alg. 2):**
  1. **Domain Construction Stage ($K = 100$ steps after reset $r$):** Saves snapshot $\phi_{\mathcal{D}} = \phi_{r + \lfloor K/2 \rfloor}$; for $t \in (r + K/2, r + K]$, records $\text{LII}_t = \mathcal{L}_{\text{suta}}(\phi_{\mathcal{D}}, x_t) - \mathcal{L}_{\text{suta}}(\phi_{\text{pre}}, x_t)$ to fit $\mathcal{G}_{\mathcal{D}} = \mathcal{N}(\mu, \sigma^2)$.
  2. **Shift Detection Stage:** Every $M=5$ utterances, evaluates $Z = \frac{\overline{\text{LII}}_{\mathcal{B}} - \mu}{\sigma / \sqrt{M}} > 2$. After $P = 2$ consecutive triggers (`patience=2`), hard-resets **$\phi_{t+1} \leftarrow \phi_{\text{pre}}$** (`100%` unsupervised).
- **Explicit Paper Limitations (`p. 20011–20012`):** Evaluates only synthetic MS-SNSD 10-noise LibriSpeech (`LS-C` 5 dB: `MD-Easy`, `MD-Hard`, `MD-Long`) + `CHiME-3`; states ***"accents, speaker characteristics, and speaking styles" remain unstudied***; under mild `10 dB` noise (`Table 6`), DSUTA (`11.5–12.4%`) trails non-continual SUTA (`10.6–12.1%`). `src/tasks/l2arctic.py` exists in the repo as a loader stub but is unused in the published paper.

### 2.4 AWMC (IEEE ASRU 2023 — DSUTA Re-implementation)
- **Mechanics (`ASR-TTA/src/strategies/awmc.py:13–115`, `config/system/awmc.yaml`):** Three models: frozen **Anchor** ($\theta_0$), trainable **Chaser** (updates **LayerNorm + encoder biases via `bitfit=True`**, `lr = 2e-4`), and EMA **Leader** ($\theta_{\text{leader}} = \theta_0 + \text{EMA}(\theta_{\text{chaser}} - \theta_0)$, $\alpha = 0.999$). Uses dual pseudo-label **CTC loss** from Anchor and Leader outputs on the single utterance $x_t$ (**no entropy/MCC**). `100%` label-free, no demographic parity awareness.

### 2.5 DMSUTA (EMNLP 2025 — Dynamic Model Bank)
- **Mechanics (`dmsuta_emnlp2025.pdf` Sec. 3.2–4.2, Eq. 1–5, Alg. 1):** Maintains bank $\mathcal{F} = \{f_1, \dots, f_m\}$ ($m = 6$ optimal in Fig. 3), all initialized from `wav2vec2-base-960h` following DSUTA's continual setup.
  1. **Dual-Criterion Selection:** $\mathcal{S}(x_t) = \{f_i \mid \text{Conf}_i(x_t) \ge \gamma_c \land \text{Var}_i(x_t) \le \tau_v\}$, where $\text{Var}_i$ is output variance across $n$ audio augmentations (volume perturbation, time-stretch, time/pitch shift, distortion). *(Sec. 4.2 states: "The variance and confidence thresholds are adaptively set to 6 and 2 multiples of the source model confidence and variance", while Table 5–6 sweep $\gamma_c \in [1.0, 1.3], \tau_v \in [2.0, 7.0]$.)*
  2. **Inference & EMA Bank Update:** Averages predictions of $f_i \in \mathcal{S}(x_t)$; updates each selected member on $x_t$ via $\mathcal{L}_{\text{em}} + \mathcal{L}_{\text{cc}}$ (`f_pre`), then applies weight EMA $\mathbf{W}_{t+1} = (1 - \alpha)\hat{\mathbf{W}}_t + \alpha \mathbf{W}_t$ (`alpha = 0.94`, Sec. 4.2).
  3. **Population Reset (`Eq. 5`):** $\mathcal{F}_{\text{reset}} = \{f_i \mid C(f_i) > \epsilon_c \lor A(f_i) < \epsilon_a\}$ resets over-updated ($> \epsilon_c$) or inactive ($< \epsilon_a$) members back to source weights (and refreshes most-updated members if $\mathcal{S}(x_t) = \emptyset$). **100% label-free.**
- **Explicit Paper Limitations (`p. 21839`):** Evaluates synthetic MS-SNSD `LS-C` and `ASR-SCEChilSC`; explicitly notes **"spontaneous speech, overlapping speakers, real-world background noise, reverberation" remain unexplored**, and **no public code** is provided.

---

## 3. Unified Code-to-Code Reproduction & Overlap Matrix

| Feature | **SUTA (2022 Official)** | **DSUTA (2024 Official)** | **DMSUTA (2025 Paper)** | **AWMC (2023 Code)** | **Our `Ungated SUTA` ([`suta.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/suta.py))** | **Our `UA-SUTA` / `UA-DSG-CTTA` ([`suta.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/suta.py), [`dsg.py`](file:///d:/dsg%20%20cta%20projet%20ctta/src/ua_dsg_ctta/dsg.py))** |
|---|---|---|---|---|---|---|
| **Stream / Batch Unit** | Utterance ($B=1$), **episodic reset** | Continual utterance stream + slow buffer ($M=5$) | Continual utterance stream, bank size $m=6$ | Continual utterance stream ($B=1$) | Continual windows ($W=8 \times 400$, microbatch $4$) | Continual windows ($W=8 \times 400$, microbatch $4$) |
| **Adapted Weights** | **LN + CNN Feat + Proj**, `lr=2e-5` (`main.py:88`) | **LN + CNN Feat + Proj**, `lr=2e-5` (`suta.yaml`) | SUTA adaptation base *(exact trainable subset `f_pre` unverified w/o code)* | **LN + Encoder Biases (BitFit)**, `lr=2e-4` | **LN layers `0..11` only (`40,448`)**, NO CNN, `lr=5e-5` | **LN `feature_proj` + layers `0..5` (`19,456`)**, NO CNN, `lr=5e-5` $\rightarrow$ `1e-5` |
| **EM Blank Filtering** | **Yes:** `argmax != 0` (`--non_blank`) | **Yes:** `argmax != 0` (`non_blank: True`) | Inherits SUTA *(exact flag unverified w/o code)* | N/A (uses CTC PL loss) | **No (`tau_blank=1.0`, all frames)** *(differs from official SUTA!)* | **Confident-blank + noisy cap:** `~((argmax==b) & p_b>0.85) & H<0.55` |
| **MCC Formulation** | `0.3*L_em + 0.7*L_mcc`, `T=2.5`, **`reweight=1+exp(-H)`**, all 32 cols | Same (`em_coef=0.3`, `T=2.5`, `reweight=True`) | Inherits SUTA (`Lem + Lcc`) | N/A | **`L_em + 0.30*L_mcc`**, `T=2.0`, unweighted, **dynamic excl. `blank_id`** | **`L_em + 0.40*L_mcc`**, `T=2.0`, **weighted `(1-p_b)`**, **dynamic excl. `blank_id`** |
| **Static Anchor / Teacher** | Episodic reset (`phi_0`) | None in default YAMLs (`l2_coef=0` stub in `suta.py`) | Bank reset + weight EMA (`0.94`) | Frozen Anchor PL + EMA Leader PL | **None** | **Frozen $\theta_0$ KL (`0.20`) on `s_ent<0.05` + $L_2$ anchor (`0.015`)** |
| **Drift / Collapse Defense** | Hard reset every utterance | Unsupervised Z-test on LII ($K=100, P=2$) $\rightarrow$ hard reset to $\phi_{\text{pre}}$ | Variance+Confidence bank selection + count/staleness member reset | Dual PL Anchor-Leader regularization | Blank guard (`0.96`) only (`steps_per_batch=2`) | **Canary DSG paired conv-bootstrap gate + exact AdamW/weight rollback + LR backoff** |
| **Transcripts Needed?** | **No** (100% unlabelled) | **No** (100% unlabelled) | **No** (100% unlabelled) | **No** (100% unlabelled) | **No** (unlabelled CV27 stream) | **Hybrid:** Unlabelled stream + **labelled 775-clip EDACC Canary** |
| **Subgroup / Disparity Control** | **No** | **No** | **No** | **No** | **No** | **Yes:** Per-stratum, worst-group, **best-group (`0.50 pp`)**, & disparity bounds |

### Critical Code-Parity Finding Revealed by Inspection
Comparing official repositories directly against our [`configs/experiment.yaml`](file:///d:/dsg%20%20cta%20projet%20ctta/configs/experiment.yaml) proves that our frozen **`"Ungated SUTA"` baseline differs substantially from official SUTA (2022) and CSUTA (2024)**:
1. Official SUTA is **episodic** (`--episodic`) with `lr=2e-5`, `--non_blank` (`argmax != 0`), `--em_coef 0.3`, `--reweight`, and `--train_feature` (including CNN layers).
2. Even continual CSUTA in DSUTA runs `steps = 1` (`N = 1`) with `--non_blank` and `lr = 2e-5`, because DSUTA Sec. 4.3 found `N > 1` causes severe collapse.
3. Our `"Ungated SUTA"` disabled blank exclusion (`tau_blank = 1.0`), inverted the loss ratio (`1.0 * EM + 0.3 * MCC`), ran `steps_per_batch = 2` continually without reset at `lr = 5e-5` on all 12 LayerNorms—making `"Ungated SUTA"` harsher/more prone to collapse than faithful CSUTA or Episodic SUTA. **Reviewers will catch this immediately unless we benchmark Episodic SUTA, DSUTA, and DMSUTA cleanly under aligned hyperparameters.**

---

## 4. Closest Prior Work, Falsifiable Novelty & Reviewer Risks

### Closest Prior Work Statement
- **Closest unlabelled CTTA baselines:** **DSUTA (EMNLP 2024)** and **DMSUTA (EMNLP 2025)** both guard `wav2vec2-base-960h` against continual drift using unsupervised multi-step checks (LII Z-test reset or multi-model EMA bank selection). **AWMC (ASRU 2023)** anchors drift via a frozen pseudo-label teacher + EMA leader.
- **One-sentence falsifiable difference:** *Unlike completely unlabelled CTTA methods (SUTA, DSUTA, DMSUTA, AWMC) that monitor only global unsupervised loss/uncertainty and cannot prevent subgroup levelling-down, our framework pairs phonetic-masked static-anchored continual adaptation with a labelled Canary Sentinel safety gate enforcing statistical non-regression on both worst-performing and best-performing speaker strata plus exact optimizer/weight rollback.*

### Evidence Required to Substantiate Novelty (and Current Risks)
1. **Reviewer Risk 1 — Strawman Baseline ("Ungated SUTA" != SOTA CTTA):** Simply beating unconstrained continual SUTA (`+2.88 pp` collapse) does not prove value over **Episodic SUTA**, **DSUTA**, **DMSUTA**, or **AWMC**. All four must run on the identical CV27$\rightarrow$EDACC (and acoustic-stress) streams.
2. **Reviewer Risk 2 — Canary Advantage Over Simple WER-Only Gate Unproven:** Adding a minimal **Overall-WER-Only Canary Gate** ablation is mandatory to isolate whether disparity and best-group bounds change acceptance decisions beyond overall WER gating alone.
3. **Reviewer Risk 3 — Unsupervised Objective Contribution Partially Overlaps SUTA `--non_blank`:** Since official SUTA already masks `argmax != 0` blanks in `L_em`, we must clearly position our `UA-SUTA` delta specifically as: (i) *margin-based blank + high-entropy exclusion* (`p_b > 0.85`, `H < 0.55`), (ii) *non-blank-mass weighted, blank-column-free MCC*, (iii) *layer-0..5 scoping*, and (iv) *explicit frozen $\theta_0$ KL/$L_2$ anchoring*.
4. **Reviewer Risk 4 — Cost of Canary Labels:** Because DSUTA/DMSUTA are 100% label-free while UA-DSG-CTTA uses `775` labelled Canary utterances, the comparison is fair **only if we explicitly quantify the supervision trade-off** (~`1.1` hours labelled audio / 20 conversations) and show why unsupervised monitors (like DSUTA LII or overall WER alone) fail to catch accent-specific regression or cross-corpus harm.
