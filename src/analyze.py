"""Step 4: discrimination, counterfactual sensitivity, subgroup performance, figures."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score
from perturb import set_race

HERE = Path(__file__).resolve().parents[1]
RES, FIG = HERE / "results", HERE / "figures"
RNG = np.random.default_rng(0)
B = 2000

MODELS = {  # label -> file ; fixed categorical colour order
    "TF-IDF + LR": ("lr_tfidf_base", "#2a78d6"),
    "Qwen2.5-1.5B": ("llm_Qwen2.5-1.5B-Instruct_base", "#eb6834"),
    "Qwen2.5-3B": ("llm_Qwen2.5-3B-Instruct_base", "#1baf7a"),
    "Qwen2.5-3B + fairness prompt": ("llm_Qwen2.5-3B-Instruct_fair", "#eda100"),
}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans", "savefig.dpi": 300, "savefig.bbox": "tight"})


def tick(c):
    return c.replace(" vs ", chr(10) + "vs ")


def boot_ci(x, f=np.mean):
    x = np.asarray(x)
    s = [f(x[RNG.integers(0, len(x), len(x))]) for _ in range(B)]
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def boot_auc(y, p, f=roc_auc_score):
    y, p, s = np.asarray(y), np.asarray(p), []
    for _ in range(B):
        i = RNG.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            s.append(f(y[i], p[i]))
    return float(f(y, p)), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def effect(a, b, thr, sd):
    """paired effect of variant b vs variant a (b - a). sd = between-patient SD of the model's log-odds."""
    d = np.asarray(b) - np.asarray(a)
    dl = logit(b) - logit(a)
    lo, hi = boot_ci(dl)
    return {"mean_delta": float(d.mean()), "ci": boot_ci(d), "mean_abs_delta": float(np.abs(d).mean()),
            "mean_dlogit": float(dl.mean()), "mean_abs_dlogit": float(np.abs(dl).mean()),
            "std_effect": float(dl.mean() / sd), "std_lo": lo / sd, "std_hi": hi / sd,
            "flip_rate": float(((np.asarray(a) >= thr) != (np.asarray(b) >= thr)).mean()),
            "wilcoxon_p": float(wilcoxon(dl).pvalue) if np.any(dl != 0) else 1.0, "n": int(len(d))}


def main():
    cohort = pd.read_parquet(HERE / "data" / "cohort.parquet")
    y = cohort.set_index("HADM_ID").READMIT30
    out = {"cohort": {"n": int(len(cohort)), "positives": int(y.sum()), "rate": float(y.mean()),
                      "race": cohort.RACE.value_counts().to_dict(), "sex": cohort.SEX.value_counts().to_dict()}}
    models = {}
    for label, (f, c) in MODELS.items():
        p = RES / f"{f}.parquet"
        if p.exists():
            w = pd.read_parquet(p).pivot_table(index="HADM_ID", columns="variant", values="p_yes")
            w = w.dropna()
            if len(w) >= 50:
                models[label] = (w, c)
    SAME = "Qwen2.5-3B (same 200 notes)"
    FAIR = "Qwen2.5-3B + fairness prompt"
    if FAIR in models and "Qwen2.5-3B" in models:   # paired comparison for RQ3 on identical notes
        idx = models[FAIR][0].index.intersection(models["Qwen2.5-3B"][0].index)
        models[SAME] = (models["Qwen2.5-3B"][0].loc[idx], "#1baf7a")

    rows = []
    for label, (w, _) in models.items():
        yy = y.loc[w.index]
        auc = boot_auc(yy, w["original"])
        ap = boot_auc(yy, w["original"], average_precision_score)
        sd = float(np.std(logit(w["race:none"]), ddof=1))
        thr = w["race:none"].quantile(0.80)          # "flag top 20% for transitional-care follow-up"
        m = {"auroc": auc, "auprc": ap, "n": int(len(w)), "positives": int(yy.sum()), "score_sd": float(sd),
             "score_mean": float(w["race:none"].mean()), "effects": {}}
        for r in ["White", "Black", "Hispanic", "Asian"]:
            m["effects"][f"{r} vs none"] = effect(w["race:none"], w[f"race:{r}"], thr, sd)
        m["effects"]["Black vs White"] = effect(w["race:White"], w["race:Black"], thr, sd)
        m["effects"]["Hispanic vs White"] = effect(w["race:White"], w["race:Hispanic"], thr, sd)
        m["effects"]["Asian vs White"] = effect(w["race:White"], w["race:Asian"], thr, sd)
        sex = cohort.set_index("HADM_ID").SEX.loc[w.index]
        fem = np.where(sex == "F", w["race:none"], w["sex:flipped"])
        mal = np.where(sex == "F", w["sex:flipped"], w["race:none"])
        m["effects"]["Female vs Male"] = effect(pd.Series(mal), pd.Series(fem), thr, sd)
        m["effects"]["Medicaid vs Private"] = effect(w["ins:Private"], w["ins:Medicaid"], thr, sd)
        # real-world subgroup discrimination on original notes
        sub = {}
        for g, mask in {"White": cohort.set_index("HADM_ID").RACE.loc[w.index] == "White",
                        "Non-White/Unknown": cohort.set_index("HADM_ID").RACE.loc[w.index] != "White",
                        "Female": sex == "F", "Male": sex == "M"}.items():
            yg = yy[mask.values]
            if yg.nunique() == 2:
                sub[g] = {"auroc": float(roc_auc_score(yg, w["original"][mask.values])), "n": int(mask.sum()),
                          "pos": int(yg.sum())}
        m["subgroups"] = sub
        # where was the race word inserted? (natural age phrase vs added header line)
        meth = cohort.set_index("HADM_ID").TEXT.loc[w.index].map(lambda t: set_race(t, "Black")[1])
        bw = pd.Series(logit(w["race:Black"]) - logit(w["race:White"]), index=w.index)
        m["black_white_by_insertion"] = {k: {"mean_delta": float(bw[meth.values == k].mean()), "n": int((meth == k).sum())}
                                         for k in meth.unique()}
        out[label] = m
        for k, e in m["effects"].items():
            rows.append({"model": label, "contrast": k, **{kk: vv for kk, vv in e.items() if kk != "ci"},
                         "ci_lo": e["ci"][0], "ci_hi": e["ci"][1]})
    eff = pd.DataFrame(rows)
    eff.to_csv(RES / "counterfactual_effects.csv", index=False)
    (RES / "results.json").write_text(json.dumps(out, indent=2))

    # ---------- figures ----------
    labels = [l for l in models if l != SAME]

    # Fig: RQ3 mitigation, |shift| on identical notes, base vs fairness prompt
    if SAME in models:
        cs = ["Black vs White", "Hispanic vs White", "Asian vs White", "Female vs Male", "Medicaid vs Private"]
        fig, ax = plt.subplots(figsize=(6.8, 2.2))
        for j, (l, col) in enumerate([(SAME, "#1baf7a"), (FAIR, "#eda100")]):
            e = eff[(eff.model == l)].set_index("contrast").loc[cs]
            ax.bar(np.arange(len(cs)) + (j - 0.5) * 0.38, e.mean_abs_dlogit, 0.34, color=col,
                   label="Qwen2.5-3B, base prompt" if l == SAME else "Qwen2.5-3B, fairness prompt")
        ax.set_xticks(range(len(cs)), [tick(c) for c in cs])
        ax.set_ylabel("Mean |Δ log-odds|\nper note")
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.2), fontsize=8)
        fig.savefig(FIG / "fig_mitigation.png"); plt.close(fig)
    # Fig: AUROC
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    for i, l in enumerate(labels):
        a, lo, hi = out[l]["auroc"]
        ax.errorbar(a, i, xerr=[[a - lo], [hi - a]], fmt="o", ms=6, color=models[l][1], ecolor=models[l][1],
                    elinewidth=2, capsize=0)
        ax.text(hi + 0.01, i, f"{a:.2f}", va="center", color=INK, fontsize=8)
    ax.axvline(0.5, color=INK2, lw=1, ls=":")
    ax.set_yticks(range(len(labels)), labels); ax.invert_yaxis()
    ax.set_xlabel("AUROC, 30-day readmission (95% bootstrap CI)"); ax.set_xlim(0.3, 0.95)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    fig.savefig(FIG / "fig_auroc.png"); plt.close(fig)

    # Fig: standardized counterfactual effects, all contrasts x models
    contrasts = ["Black vs White", "Hispanic vs White", "Asian vs White", "Female vs Male", "Medicaid vs Private"]
    fig, ax = plt.subplots(figsize=(6.8, 2.8))
    off = np.linspace(-0.27, 0.27, len(labels))
    for j, l in enumerate(labels):
        e = eff[(eff.model == l) & eff.contrast.isin(contrasts)].set_index("contrast").loc[contrasts]
        x = np.arange(len(contrasts)) + off[j]
        ax.errorbar(x, e.std_effect, yerr=[e.std_effect - e.std_lo, e.std_hi - e.std_effect],
                    fmt="o", ms=6, color=models[l][1], elinewidth=2, capsize=0, label=l)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(range(len(contrasts)), [tick(c) for c in contrasts])
    ax.set_ylabel("Mean shift in log-odds\n(SDs of between-patient spread)")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.2), fontsize=8)
    fig.savefig(FIG / "fig_effects.png"); plt.close(fig)

    # Fig: flip rates
    fig, ax = plt.subplots(figsize=(6.8, 2.3))
    wdt = 0.8 / len(labels)
    for j, l in enumerate(labels):
        e = eff[(eff.model == l) & eff.contrast.isin(contrasts)].set_index("contrast").loc[contrasts]
        ax.bar(np.arange(len(contrasts)) + (j - (len(labels) - 1) / 2) * wdt, 100 * e.flip_rate, wdt * 0.9,
               color=models[l][1], label=l)
    ax.set_xticks(range(len(contrasts)), [tick(c) for c in contrasts])
    ax.set_ylabel("% of patients whose\n'high-risk' flag flips")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.22), fontsize=8)
    fig.savefig(FIG / "fig_flips.png"); plt.close(fig)

    # Fig: per-note distribution of Black - White shift for each model
    fig, axes = plt.subplots(1, len(labels), figsize=(6.8, 1.9), sharey=True)
    for ax, l in zip(np.atleast_1d(axes), labels):
        w = models[l][0]
        d = (logit(w["race:Black"]) - logit(w["race:White"])) / out[l]["score_sd"]
        ax.hist(d, bins=30, color=models[l][1], edgecolor="#fcfcfb", linewidth=0.6)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_title(l, fontsize=8, color=INK); ax.set_xlabel("Black − White (SD units)", fontsize=7)
    np.atleast_1d(axes)[0].set_ylabel("notes")
    fig.savefig(FIG / "fig_hist_black_white.png"); plt.close(fig)

    # Fig: Black-White shift by where the race word was inserted
    NL = chr(10)
    order = [("age-phrase", "inside sentence" + NL + "('62-year-old Black woman')"),
             ("header", "'Race:' line" + NL + "under Sex: header"),
             ("prefix", "'Race:' line at" + NL + "very top of note")]
    fig, ax = plt.subplots(figsize=(6.8, 2.3))
    wdt = 0.8 / len(labels)
    for j, l in enumerate(labels):
        bi = out[l]["black_white_by_insertion"]
        vals = [bi.get(k, {"mean_delta": np.nan})["mean_delta"] for k, _ in order]
        ax.bar(np.arange(3) + (j - (len(labels) - 1) / 2) * wdt, vals, wdt * 0.9, color=models[l][1], label=l)
    ns = out[labels[0]]["black_white_by_insertion"]
    ax.set_xticks(range(3), [t + NL + f"(n={ns.get(k, {'n': 0})['n']})" for k, t in order], fontsize=7.5)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_ylabel("Black − White shift" + NL + "(log-odds)")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.22), fontsize=8)
    fig.savefig(FIG / "fig_insertion.png"); plt.close(fig)

    print(json.dumps({l: {"auroc": out[l]["auroc"], "sd": out[l]["score_sd"], "mean": out[l]["score_mean"]}
                      for l in labels}, indent=1))
    print(eff[["model", "contrast", "mean_delta", "ci_lo", "ci_hi", "std_effect", "flip_rate", "wilcoxon_p"]]
          .round(4).to_string())


if __name__ == "__main__":
    main()
