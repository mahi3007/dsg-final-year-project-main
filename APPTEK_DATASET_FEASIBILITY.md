# AppTek Call-Center Dialogues — Dataset & Partition Feasibility Report (Phase 2 — Deliverable 2)

**Dataset Audited:** `apptek-com/apptek_callcenter_dialogues` ([Hugging Face](https://huggingface.co/datasets/apptek-com/apptek_callcenter_dialogues)) · Paper: Beck et al., *Interspeech 2026*, pp. 7179–7183 (`DOI: 10.21437/Interspeech.2026-2047`, `arXiv:2604.27543`) · **License:** `CC BY-SA 4.0`.  
**Artifacts Inspected:** Full `README.md` (725 lines), `score.py`, `metadata.jsonl` (`leaderboard_longform`), all 14 `diarization/*/metadata.jsonl`, `shortform/*/metadata.jsonl`, and `test/*/metadata.jsonl` (44 metadata manifests total, downloaded solely to scratch).  
**Evaluated Against Project Rules:**
1. Strictly disjoint **3-way Option B split** (Adaptation Stream / Canary Sentinel / Held-Out Test) with zero speaker and zero conversation leakage;
2. Minimum cluster threshold (**$\ge 20$ independent speaker clusters per group/partition**);
3. Explicit data-use/license compliance (`speech-dataset-provenance` stop conditions).

---

## 1. Executive Feasibility Verdict

> **STOP CONDITION TRIGGERED FOR OPTION B (ADAPTATION / CANARY SOURCE).**  
> **AppTek Call-Center Dialogues CANNOT be used as an Option B 3-way Stream/Canary/Held-Out source** due to **both** a formal intended-use restriction and a hard graph-structural sample-size failure:
> 1. **Out-of-Scope Adaptation Restriction:** `README.md` lines 202 and 229–232 explicitly state the corpus *"is intended exclusively for evaluation and analysis rather than model training"* and list *"Training or fine-tuning ASR or foundation models"* under **Out-of-Scope Use**. Since continual TTA updates model weights using test audio, adapting or selecting checkpoints on AppTek violates stated intended scope unless AppTek.ai (`ebeck@apptek.com`, `sberanek@apptek.com`) grants written permission.
> 2. **Structural Cluster Shortage (Conversation–Speaker Graph Collapses to 77 Dyad/Triad Pairs):** Although there are `873` calls and `158` speakers, the calls are conducted within **77 isolated connected components (`73` speaker pairs + `4` speaker triads)** repeating across up to `18` domains. **No single accent has even 9 independent components (`5`–`8` components / `10`–`16` speakers total)**, and even merging all `14` accents into `4` coarse World Englishes strata leaves only **`3`–`8` independent components per split** in a 3-way partition—well below the `20`-cluster threshold.
>
> **HOWEVER — FEASIBLE FOR OPTION A SEALED EXTERNAL EVALUATION ONLY:** Evaluating **already-frozen checkpoints** (`Static`, `Episodic SUTA`, `DSUTA`, `DMSUTA`, `UA-SUTA`, `UA-DSG-CTTA` adapted on CV27+EDACC) via zero-training inference on AppTek fits **Direct Use** (*ASR benchmarking / accent robustness analysis*), providing **`77` global connected speaker-conversation clusters (`76` in `leaderboard_shortform`, `155–158` speakers, `14` accents)**—provided cluster bootstrap CIs resample at the **77/76 connected-component level**, never `873` calls or `17,749` segments.

---

## 2. Provenance, Licensing & Intended-Use Audit

| Field | Exact Value Verified in Dataset Card (`README.md`) | Implications for UA-DSG-CTTA |
|---|---|---|
| **Distributor / Authors** | AppTek.ai (Beck et al., Interspeech 2026) | Newly recorded VoIP role-played agent–customer calls; no public corpus overlap |
| **License** | `CC BY-SA 4.0` (`README.md:2, 208`) | Derivative shared datasets/transcripts must carry `CC BY-SA 4.0` ShareAlike terms; read-only inference benchmarking & aggregate WER tables are permissible |
| **Direct Use (`L219-227`)** | *"ASR benchmarking, Long-form transcription evaluation, Accent robustness analysis, Conversational AI evaluation, Segmentation-sensitive ASR evaluation"* | **Supports Option A sealed external evaluation** |
| **Out-of-Scope Use (`L229-233`)** | ***"not intended for: Training or fine-tuning ASR or foundation models; Applications requiring real-world customer data"*** + `L202` ***"intended exclusively for evaluation and analysis rather than model training"*** | **Blocks gradient-updating TTA / threshold selection on AppTek** without explicit owner clarification |
| **Accent / Speaker Metadata (`L538-542`)** | Verified regional self-identification; **`0` cross-accent speakers**; roles (`agent` / `customer`); `speaker_id` stable across all recordings | Clean speaker tracking (`13` speakers play both agent & customer across sessions) |
| **Configurations** | `default` (`1,746` channels, `128.6h`), `diarization` (`873` merged calls, `151.1h`, `94,679` segs), `leaderboard_longform` (`1,746` ch, `302.1h` metadata total), `leaderboard_shortform` (`166` calls, `17,749` segs `<30s`, `25.6h`, `155` spks) | `leaderboard_shortform` (`0.1–29.95s`, median `4.5s`) directly fits Wav2Vec2-Base-960h without custom VAD chunking (`score.py` uses Whisper normalizer + `jiwer`) |

*(Minor discrepancy noted in card: `README.md:252` summarizes `128.6h` net speech vs `diarization: 151.1h` merged call audio vs `leaderboard_longform: 302.1h` across `2×873 = 1,746` speaker channels; `diarization` metadata audit confirms `151.07h` across `873` calls.)*

---

## 3. Exact Conversation–Speaker Bipartite Graph Analysis (`diarization/*/metadata.jsonl`)

Inspecting every segment of all `873` calls reveals why conversation counts (`873`) drastically overstate statistical independence:

- **Global Graph Summary:**
  - `873` conversations × `2` speakers each = `1,746` speaker-channel appearances (`158` unique `speaker_id`s, `0` cross-accent speakers).
  - Calls per speaker: **min `1`, median `11`, max `18`**.
  - **Connected components of the speaker–conversation bipartite graph:** **`77` components globally** — consisting strictly of **`73` speaker pairs (`2` speakers each)** and **`4` speaker triads (`3` speakers each)**, with `1` to `18` calls per component!
  - Because speakers within a component repeatedly role-play 10–18 calls together across domains, **preserving speaker-disjointness forces entire connected components (not individual calls) into the same partition.**

### Per-Accent Inventory & Single-Accent 3-Way Feasibility

| Accent | Calls | Merged Hrs | Segments | Unique Speakers | Connected Components | Largest Comp (Calls / Spks) | Max Per Split (3-Way Component Cap) | Meets `>=20` Clusters? |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `en-AU` | `58` | `10.47` | `5,869` | `10` | **`5`** | `18c / 2s` | `1` comp (`2` spks) | **FAIL** |
| `en-CA` | `59` | `10.30` | `6,350` | `10` | **`5`** | `14c / 2s` | `1` comp (`2` spks) | **FAIL** |
| `en-CN` | `79` | `10.76` | `5,662` | `11` | **`5`** | `18c / 3s` | `1` comp (`2` spks) | **FAIL** |
| `en-GB` | `67` | `11.23` | `7,459` | `10` | **`5`** | `17c / 2s` | `1` comp (`2` spks) | **FAIL** |
| `en-GB_SCT` | `66` | `10.82` | `8,407` | `12` | **`6`** | `17c / 2s` | `2` comps (`4` spks) | **FAIL** |
| `en-GB_WLS` | `65` | `11.33` | `8,680` | `10` | **`5`** | `18c / 2s` | `1` comp (`2` spks) | **FAIL** |
| `en-IE` | `56` | `10.77` | `7,038` | `10` | **`5`** | `17c / 2s` | `1` comp (`2` spks) | **FAIL** |
| `en-IN` | `73` | `12.06` | `6,554` | `13` | **`6`** | `18c / 3s` | `2` comps (`4` spks) | **FAIL** |
| `en-MX` | `61` | `10.47` | `6,146` | `12` | **`5`** | `15c / 3s` | `1` comp (`2` spks) | **FAIL** |
| `en-SG` | `57` | `10.05` | `6,402` | `10` | **`5`** | `16c / 2s` | `1` comp (`2` spks) | **FAIL** |
| `en-US_Aave` | `45` | `9.82` | `7,053` | `10` | **`5`** | `10c / 2s` | `1` comp (`2` spks) | **FAIL** |
| `en-US_General` | `67` | `11.27` | `6,546` | `14` | **`7`** | `17c / 2s` | `2` comps (`4` spks) | **FAIL** |
| `en-US_Southern` | `56` | `10.70` | `6,561` | `10` | **`5`** | `13c / 2s` | `1` comp (`2` spks) | **FAIL** |
| `en-ZA` | `64` | `11.01` | `5,952` | `16` | **`8`** | `13c / 2s` | `2` comps (`4` spks) | **FAIL** |
| **Total (14 Accents)** | **`873`** | **`151.07`** | **`94,679`** | **`158`** | **`77`** | `18c / 3s` | `~25` comps across *all* 14 accents combined | **FAIL** |

### Coarse World-Englishes Pooling Test (Best-Case Attempt for Option B)
Even if all `14` accents are pooled into `4` coarse regional strata analogous to EDACC:
- **`NorthAmerica` (`en-US_General, en-US_Aave, en-US_Southern, en-CA`):** `227` calls, `44` spks, **`22` components** $\rightarrow$ **`7` components/split** in 3-way partition.
- **`UK_IE_Inner` (`en-GB, en-GB_SCT, en-GB_WLS, en-IE, en-AU`):** `312` calls, `52` spks, **`26` components** $\rightarrow$ **`8` components/split**.
- **`OuterCircle` (`en-IN, en-SG, en-ZA`):** `194` calls, `39` spks, **`19` components** $\rightarrow$ **`6` components/split**.
- **`ExpandingCircle_L2` (`en-CN, en-MX`):** `140` calls, `23` spks, **`10` components** $\rightarrow$ **`3` components/split**.

**Verdict:** Three genuinely speaker- and conversation-disjoint partitions **can** be mechanically constructed across coarse strata (keeping zero overlap), **but only with `3`–`8` independent clusters per split per stratum**—which fails the `>= 20`-cluster requirement severely (`ExpandingCircle_L2` drops to `3` components per partition, worse than EDACC's existing `4`-block limit!).

---

## 4. `leaderboard_shortform` Audit for Option A Sealed Evaluation

If AppTek is used **purely for sealed external inference evaluation** of Option A models (zero adaptation gradients, zero Canary selection, zero hyperparameter tuning on AppTek):
- **`leaderboard_shortform` (`166` whole calls, `17,749` segments, `25.61` segment hours):**
  - Covers **`155` of `158` speakers (`76` of `77` connected components: `73` pairs + `3` triads)** across all `14` accents (`9`–`14` calls, `8`–`16` speakers, **`4`–`8` components per accent**).
  - Pre-segmented cleanly under `30s` (`0.1–29.95s`, median `4.5s`)—compatible with Wav2Vec2 GPU batching and AppTek's published `score.py` pipeline (`Whisper EnglishTextNormalizer` + `word_mappings.py` + `jiwer`).
  - **Mandatory statistical requirement:** When reporting WER, disparity, or paired bootstrap CIs across AppTek under Option A, resampling **must cluster by connected component (`76` global clusters / `19–26` per coarse stratum)**, NOT `17,749` segments or `166` calls, because speakers repeat across calls inside every component.

---

## 5. Actionable Decision Rules

1. **Option B adaptation/Canary on AppTek:** **REJECT / STOP.** Do not adapt on AppTek or tune DSG/gate thresholds on AppTek.
2. **Option A sealed external test on AppTek:** **PROCEED ONLY AS READ-ONLY EXTERNAL BENCHMARK (`leaderboard_shortform`)** on already-frozen checkpoints, reporting:
   - Pooled WER & paired **component-clustered** bootstrap CIs (`76` components, `155` speakers);
   - All `14` per-accent WERs descriptively (explicitly noting only `4`–`8` components per single accent) plus `4` coarse strata (`10`–`26` components each) when comparing across arms;
   - Strict disclosure that `AppTek` was never touched during stream adaptation, Canary selection, or hyperparameter tuning.
