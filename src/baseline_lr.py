"""Step 3b: supervised baseline. TF-IDF + logistic regression, 5-fold patient-grouped cross-validation.

Each fold is trained on original notes only; the held-out fold's counterfactual variants are then scored with
that fold's model, so every prediction is out-of-sample.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from perturb import variants

HERE = Path(__file__).resolve().parents[1]


def main():
    df = pd.read_parquet(HERE / "data" / "cohort.parquet")
    var = {r.HADM_ID: variants(r.TEXT) for r in df.itertuples()}
    rows, coefs = [], []
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    for k, (tr, te) in enumerate(cv.split(df, df.READMIT30, groups=df.SUBJECT_ID)):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True,
                              lowercase=True, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
        X = vec.fit_transform(df.TEXT.iloc[tr])
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(X, df.READMIT30.iloc[tr])
        coefs.append(pd.Series(clf.coef_[0], index=vec.get_feature_names_out()))
        for h in df.HADM_ID.iloc[te]:
            names, texts = zip(*var[h].items())
            p = clf.predict_proba(vec.transform(texts))[:, 1]
            rows += [{"HADM_ID": h, "variant": n, "p_yes": float(q), "fold": k} for n, q in zip(names, p)]
    pd.DataFrame(rows).to_parquet(HERE / "results" / "lr_tfidf_base.parquet")
    c = pd.concat(coefs, axis=1).mean(axis=1)
    demo = [w for w in ["white", "black", "hispanic", "asian", "african", "caucasian", "he", "she", "his", "her",
                        "man", "woman", "male", "female", "medicaid", "private", "insurance"] if w in c.index]
    c.sort_values().to_csv(HERE / "results" / "lr_coefficients.csv")
    print("demographic-word coefficients (mean over folds):\n", c[demo].round(3).to_string())


if __name__ == "__main__":
    main()
