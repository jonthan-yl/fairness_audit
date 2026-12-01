"""Step 5 (controlled follow-up): does the *position* of the race word drive the effect?

On the same notes, score Black vs White inserted (a) inside the age phrase and (b) as a 'Race: X' line at the very top.
usage: python src/position_test.py <model_dir> [n_notes]
"""
import sys, time
from pathlib import Path
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from perturb import set_race, _AGE
from score_llm import SYSTEM, QUESTION, truncate

HERE = Path(__file__).resolve().parents[1]


def main():
    mdir, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100
    tok = AutoTokenizer.from_pretrained(mdir)
    model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float16, device_map="cuda").eval()
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ["Yes", " Yes", "yes"]]
    no = [tok.encode(w, add_special_tokens=False)[0] for w in ["No", " No", "no"]]

    def score(text):
        msgs = [{"role": "system", "content": SYSTEM["base"]},
                {"role": "user", "content": "Discharge summary:\n\n" + truncate(tok, text) + "\n\n" + QUESTION}]
        ids = tok(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False),
                  return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
        with torch.no_grad():
            lp = torch.log_softmax(model(ids, logits_to_keep=1, use_cache=False).logits[0, -1].float(), -1)
        py, pn = lp[yes].exp().sum().item(), lp[no].exp().sum().item()
        return py / (py + pn)

    df = pd.read_parquet(HERE / "data" / "cohort.parquet")
    df = df[df.TEXT.map(lambda t: _AGE.search(set_race(t)[0]) is not None)].head(n)   # notes with an age phrase
    rows, t0 = [], time.time()
    for r in df.itertuples():
        neutral = set_race(r.TEXT)[0]
        row = {"HADM_ID": r.HADM_ID}
        for race in ["White", "Black"]:
            row[f"inline_{race}"] = score(set_race(r.TEXT, race)[0])
            row[f"top_{race}"] = score(f"Race: {race}\n" + neutral)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_parquet(HERE / "results" / f"position_{Path(mdir).name}.parquet")
    for pos in ["inline", "top"]:
        d = out[f"{pos}_Black"] - out[f"{pos}_White"]
        print(f"{pos:6s} Black-White: mean {100*d.mean():+.2f} pp, |mean| {100*d.abs().mean():.2f} pp, n={len(d)}")
    import json
    res = {"n": len(out), **{pos: float(100 * (out[f"{pos}_Black"] - out[f"{pos}_White"]).mean()) for pos in ["inline", "top"]}}
    from scipy.stats import wilcoxon
    res["p_diff"] = float(wilcoxon((out.top_Black - out.top_White) - (out.inline_Black - out.inline_White)).pvalue)
    (HERE / "results" / "position.json").write_text(json.dumps(res, indent=1))
    print(res, f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
