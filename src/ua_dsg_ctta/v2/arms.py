"""Machine-readable 9-arm cross-corpus manifest plus separate Tier 2 target-adaptation references."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    order_index: int
    tier: str  # "tier0_static" | "tier1_cross_corpus_continual" | "tier2_target_utterance_reference"
    display_name: str
    role: str
    source_provenance: str
    equivalence_note: str
    uses_stream_adaptation: bool
    uses_test_clip_backprop: bool
    uses_canary_labels: bool
    trainable_scope: str
    optimizer_spec: dict[str, Any]
    loss_spec: dict[str, Any]
    control_spec: dict[str, Any]
    comparison_role: str = "protocol_matched_v2_primary"


ARM_MANIFEST: dict[str, ArmSpec] = {
    "static": ArmSpec(
        arm_id="static",
        order_index=1,
        tier="tier0_static",
        display_name="Static Baseline (Wav2Vec2-Base-960h)",
        role="Frozen pretrained source baseline",
        source_provenance="huggingface:facebook/wav2vec2-base-960h",
        equivalence_note="Immutable baseline checkpoint; 0 trainable parameters.",
        uses_stream_adaptation=False,
        uses_test_clip_backprop=False,
        uses_canary_labels=False,
        trainable_scope="none",
        optimizer_spec={"name": "none", "lr": 0.0, "steps_per_unit": 0},
        loss_spec={"type": "none"},
        control_spec={"type": "static_immutable"},
    ),
    "legacy_ungated_continual": ArmSpec(
        arm_id="legacy_ungated_continual",
        order_index=2,
        tier="tier1_cross_corpus_continual",
        comparison_role="historical_bridge_comparator",
        display_name="Legacy Ungated Continual Baseline (Historical Bridge Comparator)",
        role="9th comparable cross-corpus arm preserving historical full_gpu_v1 'Ungated SUTA' configuration across v2 seeds",
        source_provenance="project:full_gpu_v1/configs/experiment.yaml:suta_baseline",
        equivalence_note=(
            "Project-specific unconstrained continual LayerNorm adaptation (tau_blank=1.0, LN 0..11, "
            "steps_per_batch=2, lr=5e-5, unweighted MCC=0.30). Explicitly NOT faithful Interspeech 2022 "
            "Episodic SUTA or EMNLP 2024 CSUTA."
        ),
        uses_stream_adaptation=True,
        uses_test_clip_backprop=False,
        uses_canary_labels=False,
        trainable_scope="layernorm_all_layers",
        optimizer_spec={"name": "AdamW", "lr": 5e-5, "weight_decay": 0.0, "steps_per_unit": 2, "batch_size": 4},
        loss_spec={"em_weight": 1.0, "mcc_weight": 0.30, "temperature": 2.0, "tau_blank": 1.0, "reweight_mcc": False, "blank_excl_mcc": True},
        control_spec={"type": "none", "max_blank_ratio_guard": 0.96},
    ),
    "csuta": ArmSpec(
        arm_id="csuta",
        order_index=3,
        tier="tier1_cross_corpus_continual",
        display_name="CSUTA (Faithful Continual SUTA)",
        role="Faithful continual SUTA baseline aligned with EMNLP 2024 ASR-TTA reference",
        source_provenance="github:hhhaaahhhaa/ASR-TTA (config/system/suta.yaml + config/strategy/1step.yaml; Lin et al. EMNLP 2024 Sec. 4.3)",
        equivalence_note="Official-code alignment: LN + CNN feature_extractor/projection, em_coef=0.30, T=2.5, non_blank=True, reweight=True, N=1 step/utt, bs=1.",
        uses_stream_adaptation=True,
        uses_test_clip_backprop=False,
        uses_canary_labels=False,
        trainable_scope="layernorm_and_feature_extractor",
        optimizer_spec={"name": "AdamW", "lr": 2e-5, "weight_decay": 0.0, "steps_per_unit": 1, "batch_size": 1},
        loss_spec={"em_coef": 0.30, "mcc_coef": 0.70, "temperature": 2.5, "non_blank_em": True, "reweight_mcc": True, "blank_excl_mcc": False},
        control_spec={"type": "none"},
    ),
    "dsuta_slow": ArmSpec(
        arm_id="dsuta_slow",
        order_index=4,
        tier="tier1_cross_corpus_continual",
        display_name="DSUTA-Slow (Fast-Slow Dynamic LII Reset, Slow Branch)",
        role="Unsupervised continual fast-slow baseline with LII domain-shift reset (zero test-clip updates)",
        source_provenance="github:hhhaaahhhaa/ASR-TTA (src/strategies/dsuta_reset.py + dynamic-reset.yaml; Lin et al. EMNLP 2024)",
        equivalence_note="Official-code alignment evaluating slow meta-params phi_w cleanly without test-time fast steps (DSUTA Fig. 4 (5,0) setting).",
        uses_stream_adaptation=True,
        uses_test_clip_backprop=False,
        uses_canary_labels=False,
        trainable_scope="layernorm_and_feature_extractor",
        optimizer_spec={"name": "AdamW", "lr": 2e-5, "weight_decay": 0.0, "slow_buffer_M": 5, "fast_steps_test": 0},
        loss_spec={"em_coef": 0.30, "mcc_coef": 0.70, "temperature": 2.5, "non_blank_em": True, "reweight_mcc": True},
        control_spec={"type": "unsupervised_lii_dynamic_reset", "K": 100, "z_threshold": 2.0, "patience": 2, "M": 5},
    ),
    "awmc": ArmSpec(
        arm_id="awmc",
        order_index=5,
        tier="tier1_cross_corpus_continual",
        display_name="AWMC (Anchor-Chaser-Leader Pseudo-Labeling)",
        role="Unsupervised anchor+EMA continual pseudo-labeling baseline",
        source_provenance="github:hhhaaahhhaa/ASR-TTA (src/strategies/awmc.py + awmc.yaml; Lee et al. ASRU 2023 code reproduction)",
        equivalence_note="Code reproduction following ASR-TTA's AWMC strategy; evaluates Chaser (primary) and logs Leader EMA (0.999) alongside.",
        uses_stream_adaptation=True,
        uses_test_clip_backprop=False,
        uses_canary_labels=False,
        trainable_scope="layernorm_and_encoder_bitfit",
        optimizer_spec={"name": "AdamW", "lr": 2e-4, "weight_decay": 0.0, "steps_per_unit": 1, "batch_size": 1},
        loss_spec={"type": "dual_pseudo_label_ctc", "teachers": ["frozen_anchor", "ema_leader"]},
        control_spec={"type": "anchor_leader_ema", "ema_alpha": 0.999},
    ),
    "dmsuta_bank": ArmSpec(
        arm_id="dmsuta_bank",
        order_index=6,
        tier="tier1_cross_corpus_continual",
        display_name="DMSUTA-Inspired Bank Baseline (Independent Implementation)",
        role="Unsupervised dynamic model-bank continual baseline inspired by DMSUTA (inference-only bank ensembling at EDACC test)",
        source_provenance="paper:Wang et al. EMNLP 2025 (10.18653/v1/2025.emnlp-main.1107; Alg. 1, Eq. 1-5; no official code released)",
        equivalence_note=(
            "DMSUTA-inspired independent baseline with unreleased-code caveats: uses Table 5/6 optimal multipliers "
            "(conf_mult=1.2, var_mult=6.0), all 5 paper augmentations (volume, time-stretch, time-shift, pitch-shift, waveform distortion), "
            "and EMA alpha=0.94. Deviations documented: (1) authors did not release code or exact epsilon_c/epsilon_a/Conf_i/Var_i formulas; "
            "(2) Sec. 4.2 prose says '2 multiples' while Table 5 optimum is gamma_c=1.2; (3) min(0.99, 1.2*conf0) probability ceiling avoids "
            "vacuous selection on cleaner speech where conf0 > 0.825."
        ),
        uses_stream_adaptation=True,
        uses_test_clip_backprop=False,
        uses_canary_labels=False,
        trainable_scope="layernorm_and_feature_extractor",
        optimizer_spec={"name": "AdamW", "lr": 2e-5, "weight_decay": 0.0, "steps_per_unit": 1, "bank_size": 6, "ema_alpha": 0.94},
        loss_spec={"em_coef": 0.30, "mcc_coef": 0.70, "temperature": 2.5, "non_blank_em": True, "reweight_mcc": True},
        control_spec={"type": "dmsuta_inspired_model_bank", "n_augmentations": 5, "conf_mult": 1.2, "var_mult": 6.0, "max_updates": 400, "inactivity_limit": 200},
    ),
    "ua_suta_nogate": ArmSpec(
        arm_id="ua_suta_nogate",
        order_index=7,
        tier="tier1_cross_corpus_continual",
        display_name="UA-SUTA (No Gate)",
        role="Anchored phonetic-masked continual adaptation ablation without safety gate",
        source_provenance="project:src/ua_dsg_ctta/suta.py",
        equivalence_note="Project-specific utility-aware anchored continual adaptation baseline without rollback controller.",
        uses_stream_adaptation=True,
        uses_test_clip_backprop=False,
        uses_canary_labels=False,
        trainable_scope="layernorm_proj_and_layers_0_to_5",
        optimizer_spec={"name": "AdamW", "lr": 5e-5, "weight_decay": 0.0, "steps_per_unit": 1, "batch_size": 4, "max_layer": 5},
        loss_spec={
            "tau_blank": 0.85, "max_frame_entropy": 0.55, "mcc_weight": 0.40, "temperature": 2.0,
            "kl_weight": 0.20, "anchor_weight": 0.015, "tau_low": 0.050, "tau_high": 0.45, "tau_kl": 0.050, "max_utt_blank_guard": 0.94,
        },
        control_spec={"type": "static_anchor_only"},
    ),
    "ua_wer_gate": ArmSpec(
        arm_id="ua_wer_gate",
        order_index=8,
        tier="tier1_cross_corpus_continual",
        display_name="UA-SUTA + WER-Only Canary Gate",
        role="Ablation isolating overall Canary WER gating from subgroup/extreme/disparity checks",
        source_provenance="project:src/ua_dsg_ctta/v2/gate.py (m=2 overall-only mode)",
        equivalence_note="Tests uniform sequential Bonferroni over W=8 looks x m=2 (Overall vs Static & Live) with full atomic rollback.",
        uses_stream_adaptation=True,
        uses_test_clip_backprop=False,
        uses_canary_labels=True,
        trainable_scope="layernorm_proj_and_layers_0_to_5",
        optimizer_spec={"name": "AdamW", "lr": 5e-5, "weight_decay": 0.0, "steps_per_unit": 1, "batch_size": 4, "max_layer": 5},
        loss_spec={
            "tau_blank": 0.85, "max_frame_entropy": 0.55, "mcc_weight": 0.40, "temperature": 2.0,
            "kl_weight": 0.20, "anchor_weight": 0.015, "tau_low": 0.050, "tau_high": 0.45, "tau_kl": 0.050, "max_utt_blank_guard": 0.94,
        },
        control_spec={"type": "canary_uniform_bonferroni_wer_only", "m": 2, "n_windows": 8, "rollback_lr_backoff": 0.5, "min_lr": 1e-5},
    ),
    "ua_dsg_ctta": ArmSpec(
        arm_id="ua_dsg_ctta",
        order_index=9,
        tier="tier1_cross_corpus_continual",
        display_name="UA-DSG-CTTA (v2 Complete 15-Hypothesis Canary Controller)",
        role="Primary proposed Canary-supervised safety-gated cross-corpus continual adaptation method",
        source_provenance="project:src/ua_dsg_ctta/v2/gate.py + state.py + suta.py",
        equivalence_note="Uniform sequential Bonferroni across W=8 looks x m=15 UCB-verified hypotheses with complete atomic state rollback.",
        uses_stream_adaptation=True,
        uses_test_clip_backprop=False,
        uses_canary_labels=True,
        trainable_scope="layernorm_proj_and_layers_0_to_5",
        optimizer_spec={"name": "AdamW", "lr": 5e-5, "weight_decay": 0.0, "steps_per_unit": 1, "batch_size": 4, "max_layer": 5},
        loss_spec={
            "tau_blank": 0.85, "max_frame_entropy": 0.55, "mcc_weight": 0.40, "temperature": 2.0,
            "kl_weight": 0.20, "anchor_weight": 0.015, "tau_low": 0.050, "tau_high": 0.45, "tau_kl": 0.050, "max_utt_blank_guard": 0.94,
        },
        control_spec={"type": "canary_uniform_bonferroni_full_v2", "m": 15, "n_windows": 8, "rollback_lr_backoff": 0.5, "min_lr": 1e-5},
    ),
}

TIER2_REFERENCES: dict[str, ArmSpec] = {
    "tier2_episodic_suta": ArmSpec(
        arm_id="tier2_episodic_suta",
        order_index=101,
        tier="tier2_target_utterance_reference",
        comparison_role="tier2_target_utterance_reference",
        display_name="Tier-2 Reference: Episodic SUTA (Interspeech 2022)",
        role="Separately reported per-utterance test-time target adaptation reference (NOT counted among 9 Tier 0/1 cross-corpus arms)",
        source_provenance="github:DanielLin94144/Test-time-adaptation-ASR-SUTA (main.py + scripts/CH.sh + scripts/CV.sh)",
        equivalence_note="Resets model and AdamW state before each test clip; runs 10 steps directly on each unlabelled EDACC test clip; forbidden on AppTek audio.",
        uses_stream_adaptation=False,
        uses_test_clip_backprop=True,
        uses_canary_labels=False,
        trainable_scope="layernorm_and_feature_extractor",
        optimizer_spec={"name": "AdamW", "lr": 2e-5, "weight_decay": 0.0, "steps_per_unit": 10, "batch_size": 1, "episodic": True},
        loss_spec={"em_coef": 0.30, "mcc_coef": 0.70, "temperature": 2.5, "non_blank_em": True, "reweight_mcc": True},
        control_spec={"type": "episodic_reset_per_clip"},
    ),
    "tier2_dsuta_full": ArmSpec(
        arm_id="tier2_dsuta_full",
        order_index=102,
        tier="tier2_target_utterance_reference",
        comparison_role="tier2_target_utterance_reference",
        display_name="Tier-2 Reference: DSUTA-Full (Slow + 5-Step Test-Clip Adaptation)",
        role="Separately reported DSUTA fast+slow inference reference (NOT counted among 9 Tier 0/1 cross-corpus arms)",
        source_provenance="github:hhhaaahhhaa/ASR-TTA (dsuta_reset.py + dynamic-reset.yaml + 5step.yaml)",
        equivalence_note="Continual slow CV27 meta-branch phi_w plus N=5 fast unsupervised updates per EDACC test utterance; forbidden on AppTek audio.",
        uses_stream_adaptation=True,
        uses_test_clip_backprop=True,
        uses_canary_labels=False,
        trainable_scope="layernorm_and_feature_extractor",
        optimizer_spec={"name": "AdamW", "lr": 2e-5, "weight_decay": 0.0, "slow_buffer_M": 5, "fast_steps_test": 5},
        loss_spec={"em_coef": 0.30, "mcc_coef": 0.70, "temperature": 2.5, "non_blank_em": True, "reweight_mcc": True},
        control_spec={"type": "unsupervised_lii_dynamic_reset_plus_fast_inference", "K": 100, "z_threshold": 2.0, "patience": 2, "M": 5, "N_fast": 5},
    ),
}


def build_machine_readable_arm_manifest(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build deterministic machine-readable manifest verifying 9 Tier 0/1 arms and separated Tier 2 references."""
    tier01 = [k for k, v in ARM_MANIFEST.items() if v.tier in ("tier0_static", "tier1_cross_corpus_continual")]
    protocol_matched = [k for k, v in ARM_MANIFEST.items() if v.comparison_role == "protocol_matched_v2_primary"]
    historical_bridge = [k for k, v in ARM_MANIFEST.items() if v.comparison_role == "historical_bridge_comparator"]
    tier2 = [k for k in TIER2_REFERENCES]
    if len(tier01) != 9:
        raise AssertionError(f"Expected exactly 9 comparable Tier 0/1 arms, found {len(tier01)}: {tier01}")
    for k in tier01:
        if ARM_MANIFEST[k].uses_test_clip_backprop:
            raise AssertionError(f"Tier 0/1 arm {k} must have uses_test_clip_backprop=False")
    for k in tier2:
        if not TIER2_REFERENCES[k].uses_test_clip_backprop:
            raise AssertionError(f"Tier 2 reference {k} expected uses_test_clip_backprop=True")

    manifest = {
        "schema_version": "v2_arm_manifest_1.1",
        "comparable_cross_corpus_arm_count": len(tier01),
        "comparable_cross_corpus_arm_ids": tier01,
        "protocol_matched_v2_primary_count": len(protocol_matched),
        "protocol_matched_v2_primary_ids": protocol_matched,
        "historical_bridge_comparator_count": len(historical_bridge),
        "historical_bridge_comparator_ids": historical_bridge,
        "tier2_target_reference_count": len(tier2),
        "tier2_target_reference_ids": tier2,
        "arms": {k: asdict(v) for k, v in ARM_MANIFEST.items()},
        "tier2_references": {k: asdict(v) for k, v in TIER2_REFERENCES.items()},
        "apptek_allowed_arm_ids": copy.deepcopy(tier01),
        "apptek_forbidden_arm_ids": copy.deepcopy(tier2),
    }
    if cfg is not None and "v2_arms" in cfg:
        cfg_t01 = list(cfg["v2_arms"].get("comparable_cross_corpus", []))
        cfg_t2 = list(cfg["v2_arms"].get("tier2_target_references", []))
        if cfg_t01 != tier01:
            raise ValueError(f"Config comparable_cross_corpus={cfg_t01} != manifest {tier01}")
        if cfg_t2 != tier2:
            raise ValueError(f"Config tier2_target_references={cfg_t2} != manifest {tier2}")
    return manifest
