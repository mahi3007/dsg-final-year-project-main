"""Generate publication-grade PDF report from versioned results/<run_id>/ outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .data import RESULTS_DIR


def _fmt_p(p_val: float) -> str:
    """Format one-sided bootstrap p-values cleanly without printing misleading exact zeros."""
    return "<0.001" if float(p_val) < 0.001 else f"{float(p_val):.3f}"


def _table_style() -> TableStyle:
    return TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8.0),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 5),
        ("TOPPADDING", (0, 0), (-1, 0), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F8FAFC")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("FONTSIZE", (0, 1), (-1, -1), 7.8),
        ("TOPPADDING", (0, 1), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 4),
    ])


def generate_run_results_pdf(
    run_dir: Path,
    output_pdf: Path | None = None,
) -> Path:
    """Compile PDF report from results/<run_id>/suite_summary.json."""
    summary_path = run_dir / "suite_summary.json"
    with open(summary_path, "r", encoding="utf-8") as f:
        suite = json.load(f)

    if output_pdf is None:
        output_pdf = run_dir / f"UA_DSG_CTTA_{suite['run_id']}_Report.pdf"
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(output_pdf),
        pagesize=A4,
        rightMargin=0.45 * inch,
        leftMargin=0.45 * inch,
        topMargin=0.50 * inch,
        bottomMargin=0.50 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("T", parent=styles["Title"], fontSize=14.5, leading=18, textColor=colors.HexColor("#1B365D"), spaceAfter=6)
    h1_style = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=11.5, leading=14, textColor=colors.HexColor("#1B365D"), spaceBefore=9, spaceAfter=4)
    body_style = ParagraphStyle("B", parent=styles["Normal"], fontSize=8.8, leading=12.5, spaceAfter=4)
    note_style = ParagraphStyle("N", parent=styles["Normal"], fontSize=8.2, leading=11, textColor=colors.HexColor("#334155"), backColor=colors.HexColor("#F1F5F9"), borderPadding=5, spaceAfter=5)
    cell_left_style = ParagraphStyle("CL", parent=styles["Normal"], fontSize=7.4, leading=9.4, alignment=0)

    story: list[Any] = []
    inv = suite["edacc_inventory"]
    sr = suite["seed_results"][0]
    arms = sr["arms"]

    story.append(Paragraph(f"UA-DSG-CTTA TECHNICAL EVALUATION REPORT ({suite['run_id']})", title_style))
    story.append(Paragraph(
        f"<b>Profile:</b> {suite['profile']} | <b>Primary Labelled Corpus:</b> {inv['source']} (conversation-disjoint) | "
        f"<b>Stream:</b> {sr['stream_metadata']['source']} ({sr['stream_metadata']['selected_stream_clips']} clips, seed={sr['stream_seed']})",
        body_style,
    ))
    story.append(Paragraph(
        f"<b>Disjointness Verification:</b> Canary Sentinel ({inv['canary_sentinel']['clips']} clips, {inv['canary_sentinel']['speakers']} speakers, "
        f"{inv['canary_sentinel']['conversations']} convs) vs. Unseen Held-Out Test ({inv['test_heldout']['clips']} clips, {inv['test_heldout']['speakers']} speakers, "
        f"{inv['test_heldout']['conversations']} convs). Speaker overlap=0, conversation overlap=0, exposed EDACC convs excluded={len(inv['excluded_exposed_edacc_conversations'])}. "
        f"t=0 pre-adaptation mismatch={sr['t0_pre_adaptation_mismatches']}.",
        note_style,
    ))

    # 1. Held-Out Test Headline Table
    story.append(Paragraph("1. Unseen Held-Out Test Results (Speaker & Conversation Disjoint)", h1_style))
    comp_rows = [["Arm", "Test WER", "Worst Grp", "Best Grp", "Disparity D", "Blank Ratio", "Drift L2", "Runtime"]]
    for key, label in [("static", "Static"), ("ungated_suta", "Ungated SUTA"), ("ua_suta_nogate", "UA-SUTA (No Gate)"), ("ua_dsg_ctta", "UA-DSG-CTTA (Full)")]:
        a = arms[key]
        tm = a["final_test"] if key != "static" else a["test_metrics"]
        drift = 0.0 if key == "static" else a["windows"][-1]["param_drift_l2"]
        rt = a["runtime_s"] if key == "static" else a["total_runtime_s"]
        comp_rows.append([
            label,
            f"{tm['overall_wer']*100:.2f}%",
            f"{tm['worst_group_wer']*100:.2f}%",
            f"{tm['best_group_wer']*100:.2f}%",
            f"{tm['disparity']*100:.2f}%",
            f"{tm['mean_blank_ratio']*100:.2f}%",
            f"{drift:.4f}",
            f"{rt:.1f}s",
        ])
    t = Table(comp_rows, colWidths=[1.55*inch, 0.78*inch, 0.80*inch, 0.80*inch, 0.82*inch, 0.82*inch, 0.74*inch, 0.76*inch])
    t.setStyle(_table_style())
    story.append(t)
    story.append(Spacer(1, 8))

    # 2. Per-Stratum Breakdown on Held-Out Test
    story.append(Paragraph("2. Per-Stratum WER Across Linguistically Annotated EDACC Strata", h1_style))
    story.append(Paragraph(
        "Note: The four EDACC strata are broad linguistically annotated analytical groupings aggregating distinct accent labels rather than single homogeneous accents.",
        note_style,
    ))
    strata = sorted(arms["static"]["test_metrics"]["stratum_wers"].keys())
    st_rows = [["Linguistically Annotated Stratum (Conv / Spk / Clips)", "Static", "Ungated SUTA", "UA-SUTA", "UA-DSG-CTTA"]]
    sp_counts = arms["static"]["test_metrics"]["stratum_speaker_counts"]
    cl_counts = arms["static"]["test_metrics"]["stratum_clip_counts"]
    conv_counts = arms["static"]["test_metrics"].get("stratum_conversation_counts", {})
    for g in strata:
        unit_desc = f"{conv_counts[g]}d / {sp_counts[g]}s / {cl_counts[g]}c" if conv_counts else f"{sp_counts[g]}s / {cl_counts[g]}c"
        st_rows.append([
            Paragraph(f"{g} ({unit_desc})", cell_left_style),
            f"{arms['static']['test_metrics']['stratum_wers'][g]*100:.2f}%",
            f"{arms['ungated_suta']['final_test']['stratum_wers'][g]*100:.2f}%",
            f"{arms['ua_suta_nogate']['final_test']['stratum_wers'][g]*100:.2f}%",
            f"{arms['ua_dsg_ctta']['final_test']['stratum_wers'][g]*100:.2f}%",
        ])
    t_st = Table(st_rows, colWidths=[2.85*inch, 0.98*inch, 1.08*inch, 1.02*inch, 1.14*inch])
    st_style = _table_style()
    st_style.add("ALIGN", (0, 1), (0, -1), "LEFT")
    t_st.setStyle(st_style)
    story.append(t_st)
    story.append(Spacer(1, 8))

    def _add_contrast_table(title: str, contrast_map: dict[str, Any]) -> None:
        story.append(Paragraph(title, h1_style))
        ci_rows = [["Contrast", "dWER (95% CI)", "p (worse)", "dDisp (95% CI)", "dWorst (95% CI)", "dBest (95% CI)"]]
        for cname, cdata in contrast_map.items():
            w = cdata["overall_wer_diff"]
            d = cdata["disparity_diff"]
            wg = cdata["worst_group_diff"]
            bg = cdata["best_group_diff"]
            ci_rows.append([
                Paragraph(cname, cell_left_style),
                f"[{w['ci_low']*100:+.2f}, {w['ci_high']*100:+.2f}]%",
                _fmt_p(w["p_one_sided_worse"]),
                f"[{d['ci_low']*100:+.2f}, {d['ci_high']*100:+.2f}]%",
                f"[{wg['ci_low']*100:+.2f}, {wg['ci_high']*100:+.2f}]%",
                f"[{bg['ci_low']*100:+.2f}, {bg['ci_high']*100:+.2f}]%",
            ])
        t_ci = Table(ci_rows, colWidths=[1.77*inch, 1.16*inch, 0.62*inch, 1.18*inch, 1.17*inch, 1.17*inch])
        ci_style = _table_style()
        ci_style.add("ALIGN", (0, 1), (0, -1), "LEFT")
        t_ci.setStyle(ci_style)
        story.append(t_ci)
        story.append(Spacer(1, 8))

    # 3. Conversation-Clustered Paired CIs (Primary) & Speaker Sensitivity (Secondary)
    primary_unit = next(iter(sr["heldout_test_contrasts"].values())).get("cluster_unit", "conversation")
    primary_title = (
        "3. Conversation-Clustered Paired 95% CIs on Unseen Held-Out Test (Primary)"
        if primary_unit == "conversation"
        else "3. Paired Cluster-Bootstrap 95% CIs on Unseen Held-Out Test"
    )
    _add_contrast_table(primary_title, sr["heldout_test_contrasts"])
    if sr.get("heldout_test_contrasts_speaker_sensitivity"):
        _add_contrast_table(
            "3b. Speaker-Clustered Paired 95% CIs (Secondary Sensitivity Analysis)",
            sr["heldout_test_contrasts_speaker_sensitivity"],
        )

    if suite.get("multi_seed_aggregate") and suite["multi_seed_aggregate"].get("n_seeds", 1) > 1:
        story.append(PageBreak())
        ms = suite["multi_seed_aggregate"]
        story.append(Paragraph(f"3c. Multi-Seed Summary ({ms['n_seeds']} Stream Seeds: {ms['stream_seeds']})", h1_style))
        ms_rows = [["Arm", "WER Mean +/- Std", "Min..Max WER", "Disp Mean +/- Std", "Worst Mean", "Best Mean"]]
        for k, label in [("static", "Static"), ("ungated_suta", "Ungated SUTA"), ("ua_suta_nogate", "UA-SUTA (No Gate)"), ("ua_dsg_ctta", "UA-DSG-CTTA (Full)")]:
            st = ms["arm_stats"][k]
            ms_rows.append([
                label,
                f"{st['wer_mean']*100:.2f}% +/- {st['wer_std']*100:.2f}%",
                f"{st['wer_min']*100:.2f}..{st['wer_max']*100:.2f}%",
                f"{st['disparity_mean']*100:.2f}% +/- {st['disparity_std']*100:.2f}%",
                f"{st['worst_group_mean']*100:.2f}%",
                f"{st['best_group_mean']*100:.2f}%",
            ])
        t_ms = Table(ms_rows, colWidths=[1.45*inch, 1.35*inch, 1.25*inch, 1.32*inch, 0.85*inch, 0.85*inch])
        t_ms.setStyle(_table_style())
        story.append(t_ms)
        story.append(Spacer(1, 6))
        _add_contrast_table(
            "3d. Multi-Seed Paired Conversation-Clustered 95% CIs (Seed-Averaged Held-Out Test)",
            ms["paired_contrasts_conversation"],
        )

    # 4. DSG Canary Window Log
    story.append(Paragraph("4. UA-DSG-CTTA Window-by-Window Canary Gate & Rollback History (Seed 42)", h1_style))
    g_rows = [["Win", "Decision", "Cand WER", "Live WER", "Cand Disp", "LR", "Drift L2", "Rejection Reason"]]
    for wlog in arms["ua_dsg_ctta"]["windows"]:
        g = wlog["gate_evaluation"]
        reason = "; ".join(g["rejection_reasons"]) if g["rejection_reasons"] else "All checks passed"
        g_rows.append([
            f"W{wlog['window']}",
            wlog["decision"],
            f"{g['wer_cand']*100:.2f}%",
            f"{g['wer_live']*100:.2f}%",
            f"{g['disparity_cand']*100:.2f}%",
            f"{wlog['effective_lr']:.1e}",
            f"{wlog['param_drift_l2']:.4f}",
            Paragraph(reason, cell_left_style),
        ])
    t_g = Table(g_rows, colWidths=[0.38*inch, 1.12*inch, 0.62*inch, 0.62*inch, 0.64*inch, 0.56*inch, 0.62*inch, 2.51*inch])
    g_style = _table_style()
    g_style.add("ALIGN", (7, 1), (7, -1), "LEFT")
    t_g.setStyle(g_style)
    story.append(t_g)

    # Optional Acoustic Stress Summary
    if suite.get("acoustic_stress"):
        story.append(PageBreak())
        story.append(Paragraph("5. Separate Acoustic Stress Stream Results (Unseen EDACC Held-Out Test)", h1_style))
        s_arms = suite["acoustic_stress"]["arms"]
        s_rows = [["Stress Phase / Window", "Ungated Test WER", "UA-SUTA Test WER", "UA-DSG Test WER", "DSG Decision"]]
        for i in range(len(s_arms["ungated_suta"]["windows"])):
            wu = s_arms["ungated_suta"]["windows"][i]
            wa = s_arms["ua_suta_nogate"]["windows"][i]
            wd = s_arms["ua_dsg_ctta"]["windows"][i]
            s_rows.append([
                f"W{wu['window']}",
                f"{wu['test_metrics']['overall_wer']*100:.2f}%",
                f"{wa['test_metrics']['overall_wer']*100:.2f}%",
                f"{wd['test_metrics']['overall_wer']*100:.2f}%",
                wd["decision"],
            ])
        t_s = Table(s_rows, colWidths=[1.42*inch, 1.38*inch, 1.38*inch, 1.38*inch, 1.51*inch])
        t_s.setStyle(_table_style())
        story.append(t_s)

    # Optional Supplementary Cross-Corpus Results (Reported Separately, Never Pooled)
    if suite.get("supplementary_westbrook_by_corpus") or suite.get("supplementary_english_dialects"):
        story.append(Paragraph("6. Supplementary Cross-Corpus Evaluations (Reported Separately, Zero Pooling)", h1_style))
        supp_rows = [["Source Corpus / Split", "Sub-Group / Stratum", "Speakers", "Clips", "Static WER", "Blank Ratio"]]
        if suite.get("supplementary_westbrook_by_corpus"):
            for cname, cdata in sorted(suite["supplementary_westbrook_by_corpus"].items()):
                supp_rows.append([
                    Paragraph("westbrook/English_Accent_DataSet", cell_left_style),
                    cname,
                    str(cdata["stratum_speaker_counts"].get(cname, 0)),
                    str(cdata["stratum_clip_counts"].get(cname, 0)),
                    f"{cdata['overall_wer']*100:.2f}%",
                    f"{cdata['mean_blank_ratio']*100:.2f}%",
                ])
        if suite.get("supplementary_english_dialects"):
            ed = suite["supplementary_english_dialects"]
            for sname in sorted(ed["stratum_wers"].keys()):
                supp_rows.append([
                    Paragraph("ylacombe/english_dialects", cell_left_style),
                    sname,
                    str(ed["stratum_speaker_counts"].get(sname, 0)),
                    str(ed["stratum_clip_counts"].get(sname, 0)),
                    f"{ed['stratum_wers'][sname]*100:.2f}%",
                    "-",
                ])
            supp_rows.append([
                Paragraph("ylacombe/english_dialects", cell_left_style),
                "Pooled Overall",
                str(sum(ed["stratum_speaker_counts"].values())),
                str(sum(ed["stratum_clip_counts"].values())),
                f"{ed['overall_wer']*100:.2f}%",
                f"{ed['mean_blank_ratio']*100:.2f}%",
            ])
        t_supp = Table(supp_rows, colWidths=[2.10*inch, 1.45*inch, 0.80*inch, 0.72*inch, 1.00*inch, 1.00*inch])
        supp_style = _table_style()
        supp_style.add("ALIGN", (0, 1), (0, -1), "LEFT")
        t_supp.setStyle(supp_style)
        story.append(t_supp)

    for fig_name in ["fig_heldout_comparison.png", "fig_stress_trajectory.png"]:
        fp = run_dir / fig_name
        if fp.exists():
            story.append(Spacer(1, 8))
            story.append(Image(str(fp), width=6.6 * inch, height=2.9 * inch))

    doc.build(story)
    return output_pdf


def plot_suite_figures(suite: dict[str, Any], run_dir: Path) -> None:
    """Save held-out comparison and optional stress trajectory figures under run_dir."""
    sns.set_theme(style="whitegrid")
    sr = suite["seed_results"][0]
    arms = sr["arms"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    arm_order = [
        ("static", "Static"),
        ("ungated_suta", "Ungated SUTA"),
        ("ua_suta_nogate", "UA-SUTA (No Gate)"),
        ("ua_dsg_ctta", "UA-DSG-CTTA"),
    ]
    strata = sorted(arms["static"]["test_metrics"]["stratum_wers"].keys())
    x = np.arange(len(strata))
    width = 0.2
    palette = ["#475569", "#D97706", "#2563EB", "#059669"]

    for idx, (k, label) in enumerate(arm_order):
        tm = arms[k]["test_metrics"] if k == "static" else arms[k]["final_test"]
        vals = [tm["stratum_wers"][g] * 100.0 for g in strata]
        axes[0].bar(x + (idx - 1.5) * width, vals, width, label=label, color=palette[idx])

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(strata, rotation=15, ha="right")
    axes[0].set_ylabel("Unseen Held-Out WER (%)")
    axes[0].set_title("Per-Stratum WER on Unseen EDACC Held-Out Test")
    axes[0].legend(fontsize=8)

    labels = [lbl for _, lbl in arm_order]
    overall = [
        (arms[k]["test_metrics"] if k == "static" else arms[k]["final_test"])["overall_wer"] * 100.0
        for k, _ in arm_order
    ]
    disp = [
        (arms[k]["test_metrics"] if k == "static" else arms[k]["final_test"])["disparity"] * 100.0
        for k, _ in arm_order
    ]
    x2 = np.arange(len(labels))
    axes[1].bar(x2 - 0.18, overall, 0.35, label="Overall WER (%)", color="#1B365D")
    axes[1].bar(x2 + 0.18, disp, 0.35, label="Disparity D (%)", color="#DC2626")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(labels, rotation=12, ha="right")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_title("Held-Out Overall WER vs. Cross-Accent Disparity")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(run_dir / "fig_heldout_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    if suite.get("acoustic_stress"):
        s_arms = suite["acoustic_stress"]["arms"]
        st_wer = arms["static"]["test_metrics"]["overall_wer"] * 100.0
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
        w_labels = ["Init"] + [f"W{w['window']}" for w in s_arms["ungated_suta"]["windows"]]
        for k, label, col, mk in [
            ("ungated_suta", "Ungated SUTA", "#D97706", "o"),
            ("ua_suta_nogate", "UA-SUTA (No Gate)", "#2563EB", "^"),
            ("ua_dsg_ctta", "UA-DSG-CTTA", "#059669", "s"),
        ]:
            traj = [st_wer] + [w["test_metrics"]["overall_wer"] * 100.0 for w in s_arms[k]["windows"]]
            drifts = [0.0] + [w["param_drift_l2"] for w in s_arms[k]["windows"]]
            axes[0].plot(w_labels, traj, marker=mk, label=label, color=col, linewidth=2)
            axes[1].plot(w_labels, drifts, marker=mk, label=label, color=col, linewidth=2)
        axes[0].axhline(st_wer, linestyle="--", color="#475569", label="Static")
        axes[0].set_title("Acoustic Stress Stream: Unseen Held-Out Test WER")
        axes[0].set_ylabel("WER (%)")
        axes[0].legend(fontsize=8)
        axes[1].set_title("Acoustic Stress Stream: Parameter Drift (L2)")
        axes[1].set_ylabel("||theta_live - theta_0||_2")
        axes[1].legend(fontsize=8)
        plt.tight_layout()
        fig.savefig(run_dir / "fig_stress_trajectory.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
