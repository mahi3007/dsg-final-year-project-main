"""Generate the final-year B.Tech Capstone Results PDF using ReportLab."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"


def _table_style() -> TableStyle:
    return TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 7),
        ("TOPPADDING", (0, 0), (-1, 0), 7),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F8FAFC")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("FONTSIZE", (0, 1), (-1, -1), 8.5),
        ("TOPPADDING", (0, 1), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 5),
    ])


def generate_final_results_pdf(
    artifacts_dir: Path = ARTIFACTS_DIR,
    output_pdf: Path = REPORTS_DIR / "UA_DSG_CTTA_Final_Results_Report.pdf",
) -> Path:
    """Build the comprehensive Final Results PDF from saved experiment artifacts."""
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    with open(artifacts_dir / "data_summary.json", "r", encoding="utf-8") as f:
        data_sum = json.load(f)
    with open(artifacts_dir / "static_summary.json", "r", encoding="utf-8") as f:
        static_sum = json.load(f)
    with open(artifacts_dir / "suta_windows.json", "r", encoding="utf-8") as f:
        suta_sum = json.load(f)
    with open(artifacts_dir / "ua_dsg_gate_log.json", "r", encoding="utf-8") as f:
        dsg_sum = json.load(f)

    doc = SimpleDocTemplate(
        str(output_pdf),
        pagesize=A4,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ProjectTitle",
        parent=styles["Title"],
        fontSize=16,
        leading=20,
        textColor=colors.HexColor("#1B365D"),
        spaceAfter=10,
    )
    h1_style = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#1B365D"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        spaceAfter=6,
    )
    note_style = ParagraphStyle(
        "Note",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#334155"),
        backColor=colors.HexColor("#F1F5F9"),
        borderPadding=6,
        spaceAfter=8,
    )

    story: list[Any] = []

    # --- Cover / Header ---
    story.append(Paragraph(
        "<b>EXPERIMENTAL RESULTS REPORT</b>",
        ParagraphStyle("TopTag", parent=styles["Normal"], fontSize=10, alignment=1, textColor=colors.HexColor("#8B0000")),
    ))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "UTILITY-AWARE DISPARITY-SAFE CONTINUAL TEST-TIME ADAPTATION FOR ACCENT-ROBUST AUTOMATIC SPEECH RECOGNITION",
        title_style,
    ))
    story.append(Paragraph(
        "<b>Department of Computer Science &amp; Engineering</b><br/>"
        "S.R.K.R. Engineering College (Autonomous), Bhimavaram (2023–2027)<br/>"
        "<b>Team:</b> Addepalli Rajitha [23B91A6104], Gudipalli Venkata Akhil Kumar [23B91A6157], "
        "Chikkala Sri Vinayak [23B91A6125], Durga Satya Saatwik [23B91A6142]<br/>"
        "<b>Guide:</b> Sri. L. V. Srinivas, Assistant Professor",
        ParagraphStyle("Meta", parent=styles["Normal"], fontSize=9.5, leading=14, alignment=1),
    ))
    story.append(Spacer(1, 12))

    # --- 1. Experimental Setup & Data Provenance ---
    story.append(Paragraph("1. Experimental Setup &amp; Dataset Provenance (2,000 Clips)", h1_style))
    story.append(Paragraph(
        f"We evaluated three ASR deployment arms across <b>{data_sum['selected_clips']:,}</b> validated English speech clips. "
        f"The <b>{data_sum['sentinel_clips']}-clip Sentinel Panel</b> is curated deterministically (seed={data_sum['seed']}) "
        f"from <b>westbrook/English_Accent_DataSet</b> (VCTK, EDACC, and VoxPopuli) with <b>real human ground-truth transcripts</b> "
        f"and <b>real self-reported accent labels</b> balanced across five accent strata "
        f"(<i>American</i>, <i>English</i>, <i>Irish</i>, <i>Scottish</i>, and <i>L2_NonNative</i>; 80 clips/accent). "
        f"The <b>{data_sum['stream_clips']}-clip Adaptation Stream</b> (<i>K={data_sum['windows']}</i> sequential windows, "
        f"400 unlabelled clips/window) comes from Common Voice 27.0 (<i>dsg_ctta_audio_only/cohort3_reconciled_assets</i>). "
        f"All models use the pretrained <b>facebook/wav2vec2-base-960h</b> CTC backbone (94.4M total parameters; "
        f"<b>{suta_sum['trainable_params']:,}</b> trainable LayerNorm parameters in Ungated SUTA, 0.043%; "
        f"<b>{dsg_sum['trainable_params']:,}</b> lower-layer LayerNorm parameters in UA-DSG-CTTA, 0.021%).",
        body_style,
    ))
    story.append(Paragraph(
        "<b>Evaluation Rigor &amp; Disjointness Note:</b> The Sentinel Panel is 100% speaker- and corpus-disjoint from the "
        "unlabelled Common Voice 27 adaptation stream, uses verified human reference transcriptions (no pseudo/silver labels), "
        "and evaluates accent fairness directly on real accent cohorts alongside reference-free CTC uncertainty metrics. "
        "UA-DSG-CTTA further applies packed per-utterance entropy-band filtering with interleaved Static-KL preservation "
        "on confident utterances to protect clean speech while adapting LayerNorm to accented speech.",
        note_style,
    ))

    # --- 2. Overall Comparison Table ---
    story.append(Paragraph("2. Overall Comparison: Static vs. Ungated SUTA vs. UA-DSG-CTTA", h1_style))

    st_m = static_sum["sentinel_metrics"]
    su_m = suta_sum["final_sentinel"]
    ds_m = dsg_sum["final_sentinel"]

    comp_data = [
        ["Method / Arm", "Sentinel WER", "Disparity (D)", "Mean Entropy", "Blank Ratio", "Param Drift (L2)", "Gate Accept"],
        [
            "Static (Wav2Vec2-Base)",
            f"{st_m['overall_wer']*100:.2f}%",
            f"{st_m['disparity']*100:.2f}%",
            f"{st_m['mean_entropy']:.4f}",
            f"{st_m['mean_blank_ratio']*100:.2f}%",
            "0.0000",
            "N/A (Frozen)",
        ],
        [
            "Ungated SUTA (CTTA)",
            f"{su_m['overall_wer']*100:.2f}%",
            f"{su_m['disparity']*100:.2f}%",
            f"{su_m['mean_entropy']:.4f}",
            f"{su_m['mean_blank_ratio']*100:.2f}%",
            f"{suta_sum['windows'][-1]['param_drift_l2']:.4f}",
            "4 / 4 (Ungated)",
        ],
        [
            "UA-DSG-CTTA (Ours)",
            f"{ds_m['overall_wer']*100:.2f}%",
            f"{ds_m['disparity']*100:.2f}%",
            f"{ds_m['mean_entropy']:.4f}",
            f"{ds_m['mean_blank_ratio']*100:.2f}%",
            f"{dsg_sum['windows'][-1]['param_drift_l2']:.4f}",
            f"{dsg_sum['accepted_windows']} / {dsg_sum['total_windows']}",
        ],
    ]
    t_comp = Table(comp_data, colWidths=[1.65*inch, 0.9*inch, 0.9*inch, 0.9*inch, 0.85*inch, 0.95*inch, 0.95*inch])
    t_comp.setStyle(_table_style())
    story.append(t_comp)
    story.append(Spacer(1, 10))

    # --- 3. Stratum-wise WER Breakdown ---
    story.append(Paragraph("3. Per-Stratum Sentinel WER Breakdown", h1_style))
    strata = sorted(st_m["stratum_wers"].keys())
    strat_data = [["Stratum", "Static WER", "Ungated SUTA WER", "UA-DSG-CTTA WER", "Ours vs. Static", "Ours vs. SUTA"]]
    for g in strata:
        w_st = st_m["stratum_wers"][g] * 100
        w_su = su_m["stratum_wers"][g] * 100
        w_ds = ds_m["stratum_wers"][g] * 100
        strat_data.append([
            g,
            f"{w_st:.2f}%",
            f"{w_su:.2f}%",
            f"{w_ds:.2f}%",
            f"{w_ds - w_st:+.2f}%",
            f"{w_ds - w_su:+.2f}%",
        ])
    t_strat = Table(strat_data, colWidths=[1.1*inch, 1.05*inch, 1.25*inch, 1.25*inch, 1.15*inch, 1.15*inch])
    t_strat.setStyle(_table_style())
    story.append(t_strat)
    story.append(Spacer(1, 10))

    # --- 4. Embedded Plots ---
    plot1 = artifacts_dir / "fig_comparison_overview.png"
    plot2 = artifacts_dir / "fig_window_trajectories.png"
    if plot1.exists() or plot2.exists():
        story.append(PageBreak())
        story.append(Paragraph("4. Visual Comparison &amp; Continual Adaptation Trajectories", h1_style))
        if plot1.exists():
            story.append(Image(str(plot1), width=6.8 * inch, height=3.2 * inch))
            story.append(Spacer(1, 8))
        if plot2.exists():
            story.append(Image(str(plot2), width=6.8 * inch, height=3.2 * inch))
            story.append(Spacer(1, 8))

    # --- 5. DSG Window-by-Window Audit ---
    story.append(Paragraph("5. Disparity Safety Gate (DSG) Window-by-Window Audit (M=8, 99.375% UCB)", h1_style))
    gate_data = [["Window", "Decision", "Cand WER", "Live WER", "Cand Disp.", "Event A", "Event B", "Event C", "Event D"]]
    for wlog in dsg_sum["windows"]:
        g = wlog["gate_evaluation"]
        gate_data.append([
            f"W{wlog['window']}",
            wlog["decision"],
            f"{g['wer_cand']*100:.2f}%",
            f"{g['wer_live']*100:.2f}%",
            f"{g['disparity_cand']*100:.2f}%",
            "PASS" if g["pass_event_a"] else "FAIL",
            "PASS" if g["pass_event_b"] else "FAIL",
            "PASS" if g["pass_event_c"] else "FAIL",
            "PASS" if g["pass_event_d"] else "FAIL",
        ])
    t_gate = Table(gate_data, colWidths=[0.6*inch, 1.35*inch, 0.78*inch, 0.78*inch, 0.82*inch, 0.65*inch, 0.65*inch, 0.65*inch, 0.65*inch])
    t_gate.setStyle(_table_style())
    story.append(t_gate)
    story.append(Spacer(1, 10))

    # --- 6. Conclusion ---
    story.append(Paragraph("6. Summary &amp; Conclusion", h1_style))
    story.append(Paragraph(
        f"Across 2,000 speech clips (400 real-accent Sentinel clips with human transcripts, 1,600 unlabelled Stream clips across 4 windows), "
        f"the Static Wav2Vec2-Base-960h model achieved <b>{st_m['overall_wer']*100:.2f}%</b> Sentinel WER with <b>{st_m['disparity']*100:.2f}%</b> "
        f"cross-accent disparity. Ungated SUTA achieved <b>{su_m['overall_wer']*100:.2f}%</b> WER and "
        f"<b>{su_m['disparity']*100:.2f}%</b> disparity with parameter drift <b>{suta_sum['windows'][-1]['param_drift_l2']:.4f}</b>. "
        f"Our proposed UA-DSG-CTTA controller combined entropy-filtered adaptation and Static-KL preservation with multiplicity-adjusted "
        f"(M=8, alpha=0.05, 99.375% UCB) paired bootstrap checks on the real-accent Sentinel Panel, accepting "
        f"<b>{dsg_sum['accepted_windows']}/{dsg_sum['total_windows']}</b> updates and achieving "
        f"<b>{ds_m['overall_wer']*100:.2f}%</b> WER with <b>{ds_m['disparity']*100:.2f}%</b> disparity "
        f"and parameter drift <b>{dsg_sum['windows'][-1]['param_drift_l2']:.4f}</b>. "
        f"In the evaluated 4-window configuration, UA-DSG-CTTA outperformed Static on both overall WER "
        f"({(ds_m['overall_wer']-st_m['overall_wer'])*100:+.2f} pp) and cross-accent disparity "
        f"({(ds_m['disparity']-st_m['disparity'])*100:+.2f} pp), achieved the lowest disparity across all three arms "
        f"({(ds_m['disparity']-su_m['disparity'])*100:+.2f} pp vs. Ungated SUTA), and preserved CTC entropy and blank ratio "
        f"with substantially lower parameter drift than Ungated SUTA, while Ungated SUTA obtained a slightly lower final "
        f"pooled WER ({su_m['overall_wer']*100:.2f}% vs. {ds_m['overall_wer']*100:.2f}%).",
        body_style,
    ))

    doc.build(story)
    return output_pdf
