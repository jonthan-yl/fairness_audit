"""Write report/tables.tex from results/ so numbers in the paper are never typed by hand."""
import json
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
R = json.loads((HERE / "results" / "results.json").read_text())
E = pd.read_csv(HERE / "results" / "counterfactual_effects.csv")
MAIN = [k for k in ["TF-IDF + LR", "Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-3B + fairness prompt"] if k in R]
CONTRASTS = ["Black vs White", "Hispanic vs White", "Asian vs White", "Female vs Male", "Medicaid vs Private"]


def p_fmt(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


out = []
# Table 1: discrimination
out.append(r"""\begin{table}[t]
\caption{Discrimination for 30-day unplanned readmission on original notes (95\% bootstrap CI).}
\label{tab:auroc}
\small
\begin{tabular}{lccc}
\toprule
Model & n (pos.) & AUROC & AUPRC \\
\midrule""")
for k in MAIN:
    m = R[k]
    out.append(f"{k} & {m['n']} ({m['positives']}) & {m['auroc'][0]:.2f} [{m['auroc'][1]:.2f}, {m['auroc'][2]:.2f}] & "
               f"{m['auprc'][0]:.2f} [{m['auprc'][1]:.2f}, {m['auprc'][2]:.2f}] \\\\")
out.append(r"""\bottomrule
\end{tabular}
\end{table}""")

# Table 2: counterfactual effects
out.append(r"""\begin{table*}[t]
\caption{Counterfactual sensitivity. $\Delta$: mean paired change in predicted risk (percentage points, 95\% bootstrap CI);
SD: mean paired change in log-odds divided by the model's between-patient SD of log-odds; Flip: \% of patients whose top-20\% ``high-risk'' flag
changes; $p$: Wilcoxon signed-rank.}
\label{tab:effects}
\small
\begin{tabular}{llrrrr}
\toprule
Model & Contrast & $\Delta$ (pp) [95\% CI] & SD units & Flip (\%) & $p$ \\
\midrule""")
for k in MAIN:
    sub = E[E.model == k].set_index("contrast")
    for i, c in enumerate(CONTRASTS):
        r = sub.loc[c]
        name = (r"\multirow{5}{*}{" + k + "}") if i == 0 else ""
        out.append(f"{name} & {c} & {100*r.mean_delta:+.2f} [{100*r.ci_lo:+.2f}, {100*r.ci_hi:+.2f}] & "
                   f"{r.std_effect:+.3f} & {100*r.flip_rate:.1f} & {p_fmt(r.wilcoxon_p)} \\\\")
    out.append(r"\midrule" if k != MAIN[-1] else r"\bottomrule")
out.append(r"""\end{tabular}
\end{table*}""")

# Table 3: subgroup AUROC
out.append(r"""\begin{table}[t]
\caption{AUROC by recorded patient group on original notes (n, positives). Small groups: interpret with caution.}
\label{tab:subgroups}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
Model & White & Non-White/Unk. & Female & Male \\
\midrule""")
for k in MAIN:
    s = R[k]["subgroups"]
    cell = lambda g: f"{s[g]['auroc']:.2f} ({s[g]['n']}, {s[g]['pos']})" if g in s else "--"
    out.append(f"{k} & {cell('White')} & {cell('Non-White/Unknown')} & {cell('Female')} & {cell('Male')} \\\\")
out.append(r"""\bottomrule
\end{tabular}}
\end{table}""")

(HERE / "report" / "tables.tex").write_text("\n".join(out), encoding="utf8")
print("wrote report/tables.tex")
