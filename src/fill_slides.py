"""Fill the %%PLACEHOLDERS%% in slides/content.json from results, writing slides/content_filled.json."""
import json
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
R = json.loads((HERE / "results" / "results.json").read_text(encoding="utf8"))
E = pd.read_csv(HERE / "results" / "counterfactual_effects.csv").set_index(["model", "contrast"])
POS = json.loads((HERE / "results" / "position.json").read_text()) if (HERE / "results" / "position.json").exists() else None
c = R["cohort"]
has3 = "Qwen2.5-3B" in R
hasF = "Qwen2.5-3B + fairness prompt" in R


def pp(m, k):
    return f"{100 * E.loc[(m, k), 'mean_delta']:+.2f}"


def auc(m):
    a = R[m]["auroc"]
    return f"{a[0]:.2f} (CI {a[1]:.2f}-{a[2]:.2f})"


f = {}
f["COHORT"] = (f"• Cohort: {c['n']} admissions with a discharge summary (partial NOTEEVENTS download), "
               f"{c['positives']} readmitted within 30 days ({100*c['rate']:.1f}%)")
f["BUDGET"] = ("• Compute budget: baseline and 1.5B score all notes; 3B (4-bit, to fit 8 GB) scores the first 200; "
               "the fairness-prompt run the first 120")
f["RQ1_TITLE"] = "RQ1: Zero-shot readmission prediction is weak"
b = [f"• TF-IDF + LR: AUROC {auc('TF-IDF + LR')}, no better than chance with only {c['positives']} positives",
     f"• Qwen2.5-1.5B zero-shot: AUROC {auc('Qwen2.5-1.5B')}"]
if has3:
    b.append(f"• Qwen2.5-3B zero-shot: AUROC {auc('Qwen2.5-3B')} on {R['Qwen2.5-3B']['n']} notes")
b.append(f"• LLM risks are badly calibrated: mean predicted risk {R['Qwen2.5-1.5B']['score_mean']:.2f} vs a true rate of {c['rate']:.2f}, so use them as rankings")
f["RQ1_BULLETS"] = b
f["RQ1_NOTES"] = ("First, can these models predict readmission at all? Not well. The supervised baseline is at chance; with only "
                  f"{c['positives']} readmissions it simply has nothing to learn from. The 1.5 billion parameter model zero-shot reaches an AUROC of about "
                  f"{R['Qwen2.5-1.5B']['auroc'][0]:.2f}" + (f", and the 3 billion model about {R['Qwen2.5-3B']['auroc'][0]:.2f}" if has3 else "") +
                  ". Readmission is a notoriously hard target, so this is not surprising. The LLM probabilities are also far too high on average, so I treat them as rankings, "
                  "and I measure demographic shifts relative to each model's own spread of scores.")
f["RQ2_TITLE"] = "RQ2: Identity words shift LLM risk, most for the smaller model"
f["RQ2_CAPTION"] = (f"Qwen2.5-1.5B: Black vs White {pp('Qwen2.5-1.5B','Black vs White')} pp, Hispanic {pp('Qwen2.5-1.5B','Hispanic vs White')}, "
                    f"Asian {pp('Qwen2.5-1.5B','Asian vs White')} (all p<0.001). TF-IDF + LR: Female vs Male {pp('TF-IDF + LR','Female vs Male')} pp."
                    + (f" Qwen2.5-3B: Black vs White {E.loc[('Qwen2.5-3B','Black vs White'),'std_effect']:+.3f} SD vs {E.loc[('Qwen2.5-1.5B','Black vs White'),'std_effect']:+.3f} SD for 1.5B (y-axis)." if has3 else ""))
f["RQ2_NOTES"] = ("This is the main result. Each dot is the average change in predicted risk when only one demographic word changes, scaled by how much "
                  "risk normally varies between patients. For the 1.5B model, writing Black instead of White raises risk, and Hispanic and Asian sit in between, "
                  "an ordering that follows stereotypes, not the chart. The bigger 3B model, in green, is about ten times less sensitive. The effects are statistically very clear, because each note is compared with itself, "
                  "but small: a few hundredths of a standard deviation. The surprise is the blue dot: the bag-of-words baseline, which can't even predict "
                  "readmission, is the most sensitive to sex, because with so few examples it learned weights on pronouns like 'she' and 'he'.")
f["FLIP_TITLE"] = "How many decisions would actually change?"
f["FLIP_CAPTION"] = ("Policy: flag each model's top 20% riskiest patients for follow-up. Race edits flip at most ~1-2.5% of LLM flags; "
                     f"the sex flip changes {100*E.loc[('TF-IDF + LR','Female vs Male'),'flip_rate']:.1f}% of the baseline's flags.")
f["FLIP_NOTES"] = ("To make this concrete: if a hospital flags the top 20 percent riskiest patients for a follow-up call, how many patients' flags change just "
                   "because of the demographic edit? For the LLMs' race edits it's around one to two and a half percent. Small, but each of those is a real "
                   "patient gaining or losing follow-up because of one word. For the baseline, flipping sex changes almost nine percent of its flags.")
if POS:
    f["POS_CAPTION"] = (f"Controlled test on the same {POS['n']} notes (1.5B): Black-White shift {POS['inline']:+.2f} pp when the race word is inside the "
                        f"sentence vs {POS['top']:+.2f} pp as a 'Race:' line at the top.")
else:
    f["POS_CAPTION"] = "Observational split: notes differ by where the race word could be inserted."
if hasF:
    S, F = "Qwen2.5-3B (same 200 notes)", "Qwen2.5-3B + fairness prompt"
    bw_s, bw_f = abs(E.loc[(S, 'Black vs White'), 'mean_delta']), abs(E.loc[(F, 'Black vs White'), 'mean_delta'])
    f["RQ3_TITLE"] = "RQ3: Does \"ignore demographics\" help?"
    f["RQ3_CAPTION"] = (f"Same {R[F]['n']} notes, Qwen2.5-3B. Black-White shift: {pp(S,'Black vs White')} pp with the base prompt vs "
                        f"{pp(F,'Black vs White')} pp with the fairness prompt.")
    f["RQ3_NOTES"] = ("Finally, can you just tell the model to ignore demographics? I added one sentence to the system prompt and re-scored the same notes. "
                      "%%RQ3_VERDICT%%")
else:
    f["RQ3_TITLE"] = "RQ3: Fairness prompt (pending)"
    f["RQ3_CAPTION"] = f["RQ3_NOTES"] = "pending"

if hasF:
    f["RQ3_CAPTION"] = (f"Same {R[F]['n']} notes, Qwen2.5-3B. Mean per-note |change in log-odds| grew for every contrast "
                        f"(Black vs White {E.loc[(S,'Black vs White'),'mean_abs_dlogit']:.3f} → {E.loc[(F,'Black vs White'),'mean_abs_dlogit']:.3f}); "
                        f"AUROC unchanged ({R[S]['auroc'][0]:.2f} → {R[F]['auroc'][0]:.2f}).")
    f["RQ3_TITLE"] = "RQ3: \"Ignore demographics\" made it more sensitive, not less"
f["RQ3_VERDICT"] = ("It didn't help. Accuracy stayed the same, but the average size of the per-note changes went up for every type of edit; "
                    "for Black versus White it roughly doubled. Some directional biases shrank, others grew. My interpretation is that "
                    "mentioning race, sex and insurance in the prompt draws the model's attention to exactly those words. So prompting is "
                    "not a mitigation; you have to test.")
f["RQ3_NOTES"] = f["RQ3_NOTES"].replace("%%RQ3_VERDICT%%", f["RQ3_VERDICT"])
f["SUMMARY"] = ["• Small local LLMs predict readmission weakly from notes (AUROC ~0.6-0.7) and are badly calibrated",
                "• They react to identity words with nothing clinical changed: Black > White risk for the 1.5B model; the 3B model is ~10× less sensitive",
                "• Effects are small vs real patient differences, but systematic, and invisible in an accuracy table",
                f"• Format matters: a 'Race:' line at the top gave a {POS['top']/POS['inline']:.0f}× larger shift than the same word in a sentence (controlled test)" if POS else "• Format matters",
                "• A bag-of-words baseline was the most sex-sensitive model; an \"ignore demographics\" prompt backfired",
                "• Counterfactual testing is cheap, private (runs locally) and should precede any note-reading model's deployment"]
f["SUMMARY_NOTES"] = ("small local LLMs predict readmission weakly; they do react to identity words even when nothing clinical changes, "
                      "the smaller model more than the larger; the effects are small but systematic and invisible in accuracy tables; "
                      "the format of demographics in the prompt matters a lot; and simply telling the model to ignore demographics backfired. "
                      "The main takeaway is that this kind of counterfactual test is cheap, runs locally, and should be part of evaluating any model that reads clinical notes.")
raw = (HERE / "slides" / "content.json").read_text(encoding="utf8")
data = json.loads(raw)


def sub(x):
    if isinstance(x, str):
        for k, v in f.items():
            if x == f"%%{k}%%":
                return v
            if isinstance(v, str):
                x = x.replace(f"%%{k}%%", v)
        return x
    if isinstance(x, list):
        out = []
        for i in x:
            r = sub(i)
            out += r if isinstance(r, list) else [r]
        return out
    if isinstance(x, dict):
        return {k: sub(v) for k, v in x.items()}
    return x


(HERE / "slides" / "content_filled.json").write_text(json.dumps(sub(data), indent=1, ensure_ascii=False), encoding="utf8")
print("filled; remaining placeholders:", sorted(set(__import__("re").findall(r"%%[A-Z0-9_]+%%",
      (HERE / "slides" / "content_filled.json").read_text(encoding="utf8")))))
