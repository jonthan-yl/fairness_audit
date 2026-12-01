"""Workflow figure for the report and slides."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "figures" / "fig_workflow.png"
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"

fig, ax = plt.subplots(figsize=(7.2, 3.1))
ax.set_xlim(-2, 104); ax.set_ylim(-2, 43); ax.axis("off")


def box(x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc=SURF, ec=color, lw=1.6))
    ax.text(x + w / 2, y + h - 1.8, title, ha="center", va="top", fontsize=6.6, weight="bold", color=INK)
    ax.text(x + w / 2, y + h - 5.6, body, ha="center", va="top", fontsize=5.1, color=INK2, linespacing=1.45)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.1))


box(0, 20, 17, 21, "MIMIC-III", "NOTEEVENTS\n(discharge summaries)\n+ ADMISSIONS\n(30-day unplanned\nreadmission label)", BLUE)
box(20.5, 20, 17, 21, "Cohort", "1 summary per\nadmission; exclude\nin-hospital deaths\nand newborns;\npatient-grouped folds", BLUE)
box(41, 20, 21, 21, "Counterfactual notes", "race: none / White / Black /\nHispanic / Asian\nsex: pronouns, nouns and\n'Sex: M/F' header flipped\ninsurance: Medicaid / Private", ORANGE)
box(66, 31.5, 36, 9.5, "Supervised baseline", "TF-IDF + logistic regression,\ntrained on original notes only", AQUA)
box(66, 17, 36, 12.5, "Local open LLMs (zero-shot)", "Qwen2.5-1.5B / 3B-Instruct on one RTX 3070\nrisk = P(Yes) / (P(Yes) + P(No))\nbase prompt and 'ignore demographics' prompt", AQUA)
box(20.5, 0, 81.5, 12.5, "Evaluation",
    "Discrimination: AUROC / AUPRC on original notes (bootstrap CI); subgroup AUROC by recorded race and sex\n"
    "Counterfactual sensitivity: paired risk shift (Wilcoxon)  |  shift in SD units  |  flip rate of a top-20% 'high-risk' flag",
    YELLOW)

arrow(17.6, 30.5, 20.0, 30.5); arrow(38.1, 30.5, 40.5, 30.5)
arrow(62.6, 33, 65.4, 36); arrow(62.6, 28, 65.4, 23)
arrow(84, 16.2, 84, 13.4)
ax.text(0, 6, "Notes never leave\nthe local machine\n(PhysioNet DUA)", fontsize=6.0, color=INK2, va="center", style="italic")
fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
print(OUT)
