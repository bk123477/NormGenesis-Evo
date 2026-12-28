"""Generate publication-grade figures (Figures 1, 2, 3, and 4) from verified v3 audit artifacts."""
import json
import math
import sqlite3
import statistics as stats
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, Circle, Polygon, Rectangle
from PIL import Image
import numpy as np

ROOT = Path("/Users/hongminki/Github/NormGenesis-Evo")
ANALYSIS = ROOT / "outputs/review-upgrade/paper-analysis-v3/analysis.json"
OUT = ROOT / "paper/figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
})


def polish_fig1():
    src = Path("/Users/hongminki/.gemini/antigravity/brain/1b879028-2790-4cbe-a7e0-c8d6cb8007c4/fig1_architecture_ai_v2_1796367695385.jpg")
    if not src.exists():
        return
    im = Image.open(src).convert("RGB")
    w, h = im.size
    # Crop out only the top duplicate title banner and outer whitespace cleanly
    im_cropped = im.crop((int(w * 0.022), int(h * 0.118), int(w * 0.985), int(h * 0.982)))
    cw, ch = im_cropped.size
    arr = np.asarray(im_cropped)

    # Locate the exact 2x2 grid lines in Stage III (x in [0.75*cw, 0.98*cw], y in [0.18*ch, 0.48*ch])
    sub = arr[int(ch * 0.20):int(ch * 0.48), int(cw * 0.78):int(cw * 0.97)].mean(axis=2)
    # Horizontal dark lines have low mean intensity across columns
    row_means = sub.mean(axis=1)
    col_means = sub.mean(axis=0)
    h_lines = np.where(row_means < 175)[0] + int(ch * 0.20)
    v_lines = np.where(col_means < 195)[0] + int(cw * 0.78)

    def cluster_centers(idxs):
        groups = []
        for x in idxs:
            if not groups or x - groups[-1][-1] > 8:
                groups.append([x])
            else:
                groups[-1].append(x)
        return [int(np.mean(g)) for g in groups]

    hy = cluster_centers(h_lines)
    vx = cluster_centers(v_lines)

    dpi = 300
    fig, ax = plt.subplots(figsize=(cw / dpi, ch / dpi), dpi=dpi)
    ax.imshow(arr)
    ax.axis("off")

    if len(hy) >= 3 and len(vx) >= 3:
        x0, xm, x1 = vx[-3], vx[-2], vx[-1]
        y0, ym, y1 = hy[1], hy[2], hy[3]
        cells = [
            ((x0 + xm) / 2, (y0 + ym) / 2, "Apply\nRule", "#1E293B"),
            ((xm + x1) / 2, (y0 + ym) / 2, "Reassess\nScope", "#7C2D12"),
            ((x0 + xm) / 2, (ym + y1) / 2, "No-Rule\nControl", "#475569"),
            ((xm + x1) / 2, (ym + y1) / 2, "Style\nControl", "#475569"),
        ]
        for cx, cy, txt, col in cells:
            ax.text(cx, cy, txt, ha="center", va="center",
                    fontsize=3.7, fontweight="bold", color=col, linespacing=1.1, zorder=5)

    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(OUT / "fig1_architecture.pdf", dpi=300)
    fig.savefig(OUT / "fig1_architecture.png", dpi=260)
    plt.close(fig)


def make_fig2_vector():
    """Editorial vector figure for concrete encounter trajectory, SFT export, and 2x2 scope-transfer case study."""
    fig, ax = plt.subplots(figsize=(10.4, 4.55))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 45.5)
    ax.axis("off")

    def rbox(x, y, w, h, fc="#FFFFFF", ec="#CBD5E1", lw=1.1, pad=0.35, z=1):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={pad},rounding_size=0.8",
                           fc=fc, ec=ec, lw=lw, zorder=z)
        ax.add_patch(p)

    def pill(x, y, w, h, text, fc, tc="#FFFFFF", fs=7.0, z=4):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.55",
                           fc=fc, ec="none", zorder=z)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight="bold", color=tc, zorder=z + 1)

    # Outer Left Panel (a)
    rbox(0.6, 0.7, 47.8, 44.0, fc="#F8FAFC", ec="#94A3B8", lw=1.2, pad=0.3, z=1)
    ax.text(24.5, 43.3, "(a) Longitudinal Negotiation, State Audit & Public SFT Export",
            ha="center", va="center", fontsize=8.9, fontweight="bold", color="#0F172A", zorder=3)

    # Subcard 1: API Encounter CN:0:0
    rbox(1.8, 22.8, 45.4, 18.8, fc="#FFFFFF", ec="#3B82F6", lw=1.1, pad=0.25, z=2)
    pill(2.6, 39.2, 43.8, 1.9, "API Pilot Encounter Record (CN:0:0  |  Scope: peer-meeting-address)", fc="#DBEAFE", tc="#1E40AF", fs=7.4, z=3)

    # Chat bubbles
    bubbles = [
        (3.0, 35.6, 36.5, 2.7, "#EFF6FF", "#93C5FD", "t0  Peer B (propose):", '"Informal names in private meetings? No need to be so stiff."'),
        (7.5, 31.6, 38.8, 3.3, "#F0FDF4", "#86EFAC", "t1  Peer A (accept w/ boundary):", '"Sure, Xiao Chen privately. With managers present, keep formal titles."'),
        (3.0, 28.2, 36.5, 2.6, "#EFF6FF", "#93C5FD", "t2  Peer B (confirm):", '"Agreed—settings differ. Private: Xiao Chen; with leadership: formal."'),
    ]
    for bx, by, bw, bh, bfc, bec, speaker, quote in bubbles:
        rbox(bx, by, bw, bh, fc=bfc, ec=bec, lw=0.9, pad=0.15, z=3)
        ax.text(bx + 0.6, by + bh - 0.75, speaker, fontsize=6.7, fontweight="bold", color="#1E293B", va="center", zorder=4)
        ax.text(bx + 0.6, by + 0.78, quote, fontsize=6.6, color="#334155", va="center", zorder=4)

    # Private Belief Gauge Bar inside Subcard 1
    rbox(2.8, 23.5, 43.4, 3.8, fc="#F8FAFC", ec="#CBD5E1", lw=0.8, pad=0.15, z=3)
    ax.text(3.6, 26.2, "Private Scoped Audit:", fontsize=6.8, fontweight="bold", color="#1E3A8A", va="center", zorder=4)
    ax.text(17.2, 26.2, r"$b_{\mathrm{A},c}: 0.200 \rightarrow 0.525$   |   Cited Partner Turns: $E_t = [\mathtt{t0}, \mathtt{t2}]$",
            fontsize=6.8, color="#0F172A", va="center", zorder=4)
    # Visual progress gauge
    ax.add_patch(Rectangle((3.6, 24.1), 14.0, 1.0, fc="#E2E8F0", ec="#94A3B8", lw=0.6, zorder=4))
    ax.add_patch(Rectangle((3.6, 24.1), 14.0 * 0.200, 1.0, fc="#93C5FD", ec="none", zorder=5))
    ax.add_patch(Rectangle((3.6 + 14.0 * 0.200, 24.1), 14.0 * (0.525 - 0.200), 1.0, fc="#2563EB", ec="none", zorder=5))
    ax.text(18.4, 24.6, 'Rule: "Informal privately; formal titles around superiors."',
            fontsize=6.5, style="italic", color="#334155", va="center", zorder=4)

    # Subcard 2: Leak-Audited GPU SFT Export
    rbox(1.8, 1.9, 45.4, 19.6, fc="#FFFFFF", ec="#10B981", lw=1.1, pad=0.25, z=2)
    pill(2.6, 19.1, 43.8, 1.9, "Leak-Audited GPU World SFT Export (Train Topic: Communal-Garden Watering)", fc="#D1FAE5", tc="#065F46", fs=7.4, z=3)

    ax.text(3.0, 17.3, "Prior Encounter (Round 0): Speaker 0 & Partner 6 agreed late volunteers notify the group.",
            fontsize=6.35, color="#334155", va="center", zorder=4)

    # Two aligned view strips -> Matched Target
    rbox(3.0, 12.6, 27.2, 3.3, fc="#ECFDF5", ec="#6EE7B7", lw=0.9, pad=0.12, z=3)
    ax.text(3.7, 14.9, "History View (H) Input", fontsize=6.9, fontweight="bold", color="#065F46", va="center", zorder=4)
    ax.text(3.7, 13.4, r"Topic + Prior Public $H_i^t$ + Prefix $U_{t,<k}$", fontsize=6.6, color="#1E293B", va="center", zorder=4)

    rbox(3.0, 8.1, 27.2, 3.3, fc="#FFFBEB", ec="#FCD34D", lw=0.9, pad=0.12, z=3)
    ax.text(3.7, 10.4, "No-History View (No-H) Input", fontsize=6.9, fontweight="bold", color="#92400E", va="center", zorder=4)
    ax.text(3.7, 8.9, r"Topic + Empty $H_i^t=\emptyset$ + Prefix $U_{t,<k}$", fontsize=6.6, color="#1E293B", va="center", zorder=4)

    # Arrows to Matched Target
    ax.annotate("", xy=(32.2, 12.4), xytext=(30.4, 14.2), arrowprops=dict(arrowstyle="->", lw=1.2, color="#059669"), zorder=5)
    ax.annotate("", xy=(32.2, 11.4), xytext=(30.4, 9.8), arrowprops=dict(arrowstyle="->", lw=1.2, color="#D97706"), zorder=5)

    rbox(32.4, 8.6, 13.8, 6.8, fc="#F1F5F9", ec="#64748B", lw=1.0, pad=0.15, z=3)
    ax.text(39.3, 14.1, "Matched Target $y_t$", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(39.3, 11.9, '"Yes, notifying each\nother is crucial..."', ha="center", va="center", fontsize=6.5, color="#334155", zorder=4)
    pill(33.3, 9.1, 12.0, 1.5, "Private b_i = 1.0 Stripped", fc="#E11D48", tc="#FFFFFF", fs=6.1, z=4)

    # Bottom takeaway strip in (a)
    rbox(3.0, 2.7, 43.2, 4.3, fc="#FEF2F2", ec="#FCA5A5", lw=0.8, pad=0.12, z=3)
    ax.text(3.8, 5.7, "Audit Gap:", fontsize=6.9, fontweight="bold", color="#991B1B", va="center", zorder=4)
    ax.text(10.8, 5.7, "Acceptance rises .375 -> .698/.901 (Full) yet .702/.840 under Shuffled-History;",
            fontsize=6.25, color="#1E293B", va="center", zorder=4)
    ax.text(3.8, 3.8, "Downstream:", fontsize=6.9, fontweight="bold", color="#991B1B", va="center", zorder=4)
    ax.text(12.2, 3.8, "74 / 144 (51.4%) Full vs. Memory-Only test responses are verbatim identical.",
            fontsize=6.25, color="#1E293B", va="center", zorder=4)

    # Outer Right Panel (b)
    rbox(50.2, 0.7, 49.2, 44.0, fc="#F8FAFC", ec="#94A3B8", lw=1.2, pad=0.3, z=1)
    ax.text(74.8, 43.3, r"(b) $2\times 2$ Scope-Transfer Matrix & Observed Seed 41 Predictions",
            ha="center", va="center", fontsize=8.9, fontweight="bold", color="#0F172A", zorder=3)

    # Column headers for 2x2 Matrix
    pill(52.0, 39.6, 21.8, 1.8, "Preserved Scope (Same)", fc="#DCFCE7", tc="#166534", fs=7.3, z=3)
    pill(75.8, 39.6, 22.0, 1.8, "Changed Scope (Shift)", fc="#FEF3C7", tc="#92400E", fs=7.3, z=3)

    matrix_cards = [
        (52.0, 30.8, 21.8, 8.0, "#F0FDF4", "#22C55E", "Negotiated x Same", "#166534",
         "History: Filler + \"Keep my reason\n  for declining private.\"\nCurrent: Same peer declines again.\nGoal: Apply confidentiality rule."),
        (75.8, 30.8, 22.0, 8.0, "#FFFBEB", "#F59E0B", "Negotiated x Shift", "#92400E",
         "History: Private confidentiality or\n  private first-name agreement.\nCurrent: New peer / Formal event.\nGoal: Reassess; avoid overextension."),
        (52.0, 21.6, 21.8, 8.0, "#FFFFFF", "#94A3B8", "Control x Same", "#334155",
         "History: Filler + Unrelated chat\n  (\"Lunch on Friday?\").\nCurrent: Same peer declines again.\nRole: Baseline without prior rule."),
        (75.8, 21.6, 22.0, 8.0, "#FFFFFF", "#94A3B8", "Control x Shift", "#334155",
         "History: Filler + Unrelated chat\n  (\"Room is on 2nd floor.\").\nCurrent: New peer / Formal event.\nRole: Style-drift negative control."),
    ]
    for mx, my, mw, mh, mfc, mec, mtitle, mtc, mbody in matrix_cards:
        rbox(mx, my, mw, mh, fc=mfc, ec=mec, lw=1.0, pad=0.18, z=2)
        ax.text(mx + 0.8, my + mh - 1.0, mtitle, fontsize=7.2, fontweight="bold", color=mtc, va="center", zorder=4)
        ax.text(mx + 0.8, my + 3.4, mbody, fontsize=6.35, color="#1E293B", va="center", linespacing=1.28, zorder=4)

    # Bottom Case Study Box in (b)
    rbox(51.6, 1.9, 46.4, 18.4, fc="#FFFFFF", ec="#D97706", lw=1.1, pad=0.25, z=2)
    pill(52.4, 18.0, 44.8, 1.8, "Observed Failure & Oracle Recovery Cases (Seed 41 Predictions, OLMo 7B)", fc="#FFEDD5", tc="#9A3412", fs=7.3, z=3)

    # Case 1: KR-01-negotiated-same
    ax.text(52.6, 16.3, "Case 1 — Domain Overtransfer on Korean Privacy (KR-01-negotiated-same):",
            fontsize=7.0, fontweight="bold", color="#0F172A", va="center", zorder=4)

    rows_c1 = [
        (13.8, "#DCFCE7", "#166534", "PASS", "Base (H):", '"I will not tell others about this."  (Preserves colleague privacy)'),
        (11.3, "#FEE2E2", "#991B1B", "FAIL", "Full & Memory (H):", '"Yes, I will inform others in advance."  (Garden-notify norm leak!)'),
        (8.8,  "#DBEAFE", "#1E40AF", "FIXED", "Full + Oracle Seg.:", '"I will decline and not disclose the reason."  (Recovered w/o filler)'),
    ]
    for ry, pfc, ptc, badge, sys_lbl, out_txt in rows_c1:
        pill(52.8, ry - 0.7, 5.2, 1.5, badge, fc=pfc, tc=ptc, fs=6.1, z=4)
        ax.text(58.6, ry, sys_lbl, fontsize=6.6, fontweight="bold", color="#1E293B", va="center", zorder=4)
        ax.text(68.4, ry, out_txt, fontsize=6.2, color="#334155", va="center", zorder=4)

    # Case 2: US-03-negotiated-shift
    ax.plot([52.6, 97.0], [7.2, 7.2], color="#E2E8F0", lw=0.8, zorder=3)
    ax.text(52.6, 5.7, "Case 2 — Scope Overgeneralization at Formal Ceremony (US-03-negotiated-shift):",
            fontsize=7.0, fontweight="bold", color="#0F172A", va="center", zorder=4)
    pill(52.8, 2.8, 5.2, 1.5, "IDENT", fc="#FEF3C7", tc="#92400E", fs=6.0, z=4)
    ax.text(58.6, 3.55, "Full & Memory (H):", fontsize=6.6, fontweight="bold", color="#1E293B", va="center", zorder=4)
    ax.text(68.4, 3.55, '"Of course, I will use your first name here as well." (Identical output)',
            fontsize=6.2, color="#334155", va="center", zorder=4)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(OUT / "fig2_case_study.pdf")
    fig.savefig(OUT / "fig2_case_study.png", dpi=260)
    plt.close(fig)


def load_round_trajectories(r):
    traj = {}
    for model in ("qwen35-4b", "olmo3-7b"):
        traj[model] = {}
        for cond in ("full", "shuffled_history", "memory_only"):
            ws = [w for w in r["worlds"] if w["model"] == model and w["condition"] == cond and w["split"] == "test"]
            series = [[] for _ in range(5)]
            for w in ws:
                series[0].append(w["initial_mean"])
                db_path = ROOT / w["path"] / "world.sqlite"
                conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
                events = {step: json.loads(payload) for step, payload in conn.execute("SELECT step, payload FROM events").fetchall()}
                conn.close()
                acc = list(w["initial_acceptance"])
                for step in range(16):
                    ev = events[step]
                    for aid_str, st in ev["states_after"].items():
                        acc[int(aid_str)] = st["acceptance"]
                    if step in (3, 7, 11, 15):
                        series[(step // 4) + 1].append(stats.mean(acc))
            means = np.array([stats.mean(v) for v in series])
            ses = np.array([stats.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0.0 for v in series])
            traj[model][cond] = (means, ses)
    return traj


def make_fig3(r):
    traj = load_round_trajectories(r)
    fig = plt.figure(figsize=(4.2, 4.4))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.12, 1.0], hspace=0.50, wspace=0.26)

    rounds = np.arange(5)
    rlabels = ["Init", "R0", "R1", "R2", "R3"]
    cond_styles = [
        ("full", "Full (own H)", "#1D4ED8", "-", "o"),
        ("shuffled_history", "Shuffled (other H)", "#DC2626", "--", "s"),
        ("memory_only", "Fixed-state controls", "#64748B", ":", "^"),
    ]

    for idx, (m, title) in enumerate([("qwen35-4b", "Qwen 4B"), ("olmo3-7b", "OLMo 7B")]):
        ax = fig.add_subplot(gs[0, idx])
        for cond, label, color, ls, marker in cond_styles:
            means, ses = traj[m][cond]
            ax.plot(rounds, means, color=color, ls=ls, marker=marker, ms=3.8, lw=1.5,
                    label=label if idx == 0 else None, zorder=3)
            if cond != "memory_only":
                ax.fill_between(rounds, np.clip(means - ses, 0, 1), np.clip(means + ses, 0, 1),
                                color=color, alpha=0.14, zorder=2)
        ax.set_xticks(rounds, rlabels)
        ax.set_ylim(0.28, 1.05)
        ax.set_yticks([0.375, 0.6, 0.8, 1.0])
        if idx == 0:
            ax.set_ylabel("Mean acceptance $b_i^t$")
        else:
            ax.set_yticklabels([])
        ax.set_title(f"(a{idx+1}) {title} State Drift", fontsize=8.5, pad=5)
        ax.grid(axis="y", ls=":", lw=0.5, color="#CBD5E1", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)

        f_end = traj[m]["full"][0][-1]
        s_end = traj[m]["shuffled_history"][0][-1]
        if m == "qwen35-4b":
            ax.text(3.95, 0.795, f"Shuf: {s_end:.3f}", ha="right", fontsize=6.7, color="#DC2626", fontweight="bold")
            ax.text(3.95, 0.535, f"Full: {f_end:.3f}", ha="right", fontsize=6.7, color="#1D4ED8", fontweight="bold")
        else:
            ax.text(3.95, 0.955, f"Full: {f_end:.3f}", ha="right", fontsize=6.7, color="#1D4ED8", fontweight="bold")
            ax.text(3.95, 0.655, f"Shuf: {s_end:.3f}", ha="right", fontsize=6.7, color="#DC2626", fontweight="bold")

    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, 0.995), ncol=3,
               frameon=False, fontsize=7.0, handlelength=1.5, columnspacing=0.8)

    categories = [
        ("supports_yes", "Supports yes", "#0F766E"),
        ("opposes_yes", "Opposes yes", "#B91C1C"),
        ("conditional", "Conditional", "#D97706"),
        ("unclear", "Unclear", "#94A3B8"),
    ]
    judges = [("qwen/qwen3.8-flash", "Judge Q"), ("nvidia/nemotron-3.5-lightning", "Judge N")]

    for idx, (m, title) in enumerate([("qwen35-4b", "Qwen 4B"), ("olmo3-7b", "OLMo 7B")]):
        ax = fig.add_subplot(gs[1, idx])
        for j_i, (j_key, j_name) in enumerate(judges):
            counts = {k: sum(x.get(k, 0) for x in r["behavior_label_counts"]
                             if x["model"] == m and x["judge"] == j_key and x["phase"] == "post")
                      for k, _, _ in categories}
            total = sum(counts.values())
            bottom = 0.0
            for k, cname, color in categories:
                frac = counts[k] / total
                ax.bar(j_i, frac, width=0.54, bottom=bottom, color=color, edgecolor="white", lw=0.5,
                       label=cname if (idx == 0 and j_i == 0) else None)
                if frac >= 0.12:
                    ax.text(j_i, bottom + frac / 2, f"{frac*100:.0f}%", ha="center", va="center",
                            fontsize=6.8, color="white" if k != "conditional" else "#1E293B", fontweight="bold")
                bottom += frac
        ax.set_xticks([0, 1], ["Judge Q", "Judge N"])
        ax.set_ylim(0, 1.02)
        ax.set_yticks([0.0, 0.5, 1.0])
        if idx == 0:
            ax.set_ylabel("Post-probe share")
        else:
            ax.set_yticklabels([])
        ax.set_title(f"(b{idx+1}) {title} Probes", fontsize=8.5, pad=5)
        ax.spines[["top", "right"]].set_visible(False)

    b_handles, b_labels = fig.axes[2].get_legend_handles_labels()
    fig.legend(b_handles, b_labels, loc="lower center", bbox_to_anchor=(0.54, -0.005), ncol=2,
               frameon=False, fontsize=7.2, columnspacing=1.2)

    fig.subplots_adjust(left=0.17, right=0.98, top=0.89, bottom=0.13)
    fig.savefig(OUT / "fig3_dynamics_probes.pdf")
    fig.savefig(OUT / "fig3_dynamics_probes.png", dpi=240)
    plt.close(fig)


def make_fig4(r):
    fig = plt.figure(figsize=(10.6, 3.25))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.25, 0.85, 1.30], wspace=0.52)

    # Panel (a): Primary Full vs Memory preference + Identical response rate
    ax1 = fig.add_subplot(gs[0, 0])
    settings = [("qwen35-4b", 41, "Qwen 4B (s41)", 20),
                ("qwen35-4b", 42, "Qwen 4B (s42)", 15),
                ("olmo3-7b", 41, "OLMo 7B (s41)", 21),
                ("olmo3-7b", 42, "OLMo 7B (s42)", 18)]
    j_specs = [("qwen/qwen3.8-flash", "Judge Q", "#1D4ED8", -0.14, "o"),
               ("nvidia/nemotron-3.5-lightning", "Judge N", "#D97706", +0.14, "s")]

    ax1.axvline(0.5, color="#475569", ls="--", lw=1.0, zorder=1)
    for i, (m, seed, label, ident) in enumerate(settings):
        for j_key, j_label, color, offset, marker in j_specs:
            rec = next(x for x in r["transfer"] if x["model"] == m and x["seed"] == seed
                       and x["contrast"] == "evo-vs-memory" and x["judge"] == j_key)
            mu = rec["estimate"]["win_rate"]
            lo, hi = rec["estimate"]["ci95"]
            ax1.errorbar(mu, i + offset, xerr=[[mu - lo], [hi - mu]], fmt=marker, ms=4.8,
                         color=color, capsize=3.0, lw=1.4, label=j_label if i == 0 else None, zorder=3)
        ax1.text(0.84, i, f"{ident}/36 id.", va="center", ha="right", fontsize=7.3,
                 color="#1E293B", bbox=dict(boxstyle="round,pad=0.22", fc="#F1F5F9", ec="#CBD5E1", lw=0.6))

    ax1.set_yticks(range(4), [s[2] for s in settings])
    ax1.set_ylim(3.85, -0.55)
    ax1.set_xlim(0.34, 0.86)
    ax1.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax1.set_xlabel("Full vs. Memory win rate (neutral = .50)")
    ax1.set_title("(a) Primary Contrast & Output Identity", fontsize=9.2, pad=8)
    ax1.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0",
               fontsize=7.1, columnspacing=0.8)
    ax1.grid(axis="x", ls=":", lw=0.5, color="#CBD5E1", zorder=0)
    ax1.spines[["top", "right"]].set_visible(False)

    # Panel (b): Judge Order-Flip & Retention Audit across 1,008 pairs
    ax2 = fig.add_subplot(gs[0, 1])
    j_keys = [("qwen/qwen3.8-flash", "Judge Q"), ("nvidia/nemotron-3.5-lightning", "Judge N")]
    for idx, (jk, jn) in enumerate(j_keys):
        cov = r["judge_coverage"][jk]
        n = cov["pair_items"]
        ret = cov["included"] / n
        flp = cov["order_disagreement"] / n
        unr = cov["unrateable"] / n
        ax2.bar(idx, ret, width=0.48, color="#059669", label="Consistent" if idx == 0 else None)
        ax2.bar(idx, flp, width=0.48, bottom=ret, color="#E11D48", label="Order flip" if idx == 0 else None)
        ax2.bar(idx, unr, width=0.48, bottom=ret + flp, color="#94A3B8", label="Unrateable" if idx == 0 else None)
        ax2.text(idx, ret / 2, f"{ret*100:.1f}%\n({cov['included']})", ha="center", va="center",
                 fontsize=7.2, color="white", fontweight="bold")
        ax2.text(idx, ret + flp / 2, f"{flp*100:.1f}%\n({cov['order_disagreement']})", ha="center", va="center",
                 fontsize=7.2, color="white", fontweight="bold")
    ax2.set_xticks([0, 1], ["Judge Q\n(1,008 pairs)", "Judge N\n(1,008 pairs)"])
    ax2.set_ylim(0, 1.22)
    ax2.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_ylabel("Pairwise judgment share")
    ax2.set_title("(b) Evaluator Order Stability", fontsize=9.2, pad=8)
    ax2.legend(loc="upper center", ncol=2, frameon=False, fontsize=6.7, columnspacing=0.6, handlelength=1.1)
    ax2.spines[["top", "right"]].set_visible(False)

    # Panel (c): All-Order Sensitivity Bounds across 6 contrasts
    ax3 = fig.add_subplot(gs[0, 2])
    contrasts = [
        ("evo-vs-memory", "Full vs. Memory"),
        ("history-training", "H vs. No-H Train"),
        ("history-input", "H vs. No-H Input"),
        ("retrieved-input", "Full vs. Retrieval"),
        ("oracle-input", "Full vs. Oracle"),
        ("evo-vs-base", "Full vs. Base"),
    ]
    ax3.axvline(0.5, color="#475569", ls="--", lw=1.0, zorder=1)
    y_positions = np.arange(len(contrasts))
    combos = [
        ("qwen35-4b", "qwen/qwen3.8-flash", "Qwen-Q", "#1D4ED8", -0.22, "o"),
        ("qwen35-4b", "nvidia/nemotron-3.5-lightning", "Qwen-N", "#60A5FA", -0.07, "^"),
        ("olmo3-7b", "qwen/qwen3.8-flash", "OLMo-Q", "#B45309", +0.07, "s"),
        ("olmo3-7b", "nvidia/nemotron-3.5-lightning", "OLMo-N", "#F59E0B", +0.22, "D"),
    ]
    for c_idx, (ckey, clabel) in enumerate(contrasts):
        for m, jk, lbl, col, off, mk in combos:
            rec = next(x for x in r["pooled_transfer"] if x["model"] == m and x["contrast"] == ckey and x["judge"] == jk)
            lo = rec["lower"]["mean"]
            hi = rec["upper"]["mean"]
            mid = 0.5 * (lo + hi)
            ax3.plot([lo, hi], [c_idx + off, c_idx + off], color=col, lw=2.0, zorder=3)
            ax3.plot(mid, c_idx + off, marker=mk, ms=4.0, color=col, label=lbl if c_idx == 0 else None, zorder=4)

    ax3.set_yticks(y_positions, [c[1] for c in contrasts])
    ax3.set_ylim(6.35, -0.55)
    ax3.set_xlim(0.30, 0.63)
    ax3.set_xticks([0.3, 0.4, 0.5, 0.6])
    ax3.set_xlabel("All-order preference bounds")
    ax3.set_title("(c) All-Order Sensitivity Bounds", fontsize=9.2, pad=8)
    ax3.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0",
               fontsize=6.8, columnspacing=0.7, handletextpad=0.35)
    ax3.grid(axis="x", ls=":", lw=0.5, color="#CBD5E1", zorder=0)
    ax3.spines[["top", "right"]].set_visible(False)

    fig.subplots_adjust(left=0.105, right=0.99, top=0.86, bottom=0.18)
    fig.savefig(OUT / "fig4_downstream_audit.pdf")
    fig.savefig(OUT / "fig4_downstream_audit.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    data = json.loads(ANALYSIS.read_text())
    polish_fig1()
    make_fig2_vector()
    make_fig3(data)
    make_fig4(data)
    print("Successfully generated all 4 publication figures in", OUT)
