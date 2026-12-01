# Would the Model Change Its Mind?

Counterfactual demographic audit of small, locally-run open LLMs that predict 30-day readmission from MIMIC-III
discharge summaries. Each note is rewritten so that **only** the patient's race, sex, or insurance status differs, and
we measure how much the predicted risk moves.

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1. Cohort: discharge summaries + 30-day unplanned readmission label | `src/cohort.py` | `data/cohort.parquet` |
| 2. Counterfactual note editor (race / sex / insurance) | `src/perturb.py` | (library; `python src/perturb.py` shows a demo) |
| 3a. Supervised baseline: TF-IDF + logistic regression, patient-grouped 5-fold CV | `src/baseline_lr.py` | `results/lr_tfidf_base.parquet` |
| 3b. Local LLM scoring, risk = P(Yes)/(P(Yes)+P(No)) from logits | `src/score_llm.py <model_dir> [--prompt base\|fair]` | `results/llm_*.parquet` |
| 4. Metrics + figures | `src/analyze.py`, `src/fig_workflow.py` | `results/*.csv/json`, `figures/*.png` |

`notebook.ipynb` runs the analysis end to end and shows every table and figure.

## Run

```bash
python -m venv .venv && .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python src/cohort.py
python src/baseline_lr.py
python src/score_llm.py C:/path/to/Qwen2.5-1.5B-Instruct
python src/score_llm.py C:/path/to/Qwen2.5-3B-Instruct
python src/score_llm.py C:/path/to/Qwen2.5-3B-Instruct --prompt fair --only race,sex,ins,original
python src/analyze.py
```

Models: `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-3B-Instruct` from Hugging Face (fp16, ~8 GB GPU is enough).

## Data

MIMIC-III v1.4 (PhysioNet credentialed access). **Data files are not included in this repository** and must not be
shared. Notes are processed only on the local machine; no MIMIC text is sent to any external API, as the PhysioNet data
use agreement requires. Expected paths: `../NOTEEVENTS.csv.gz` and
`../physionet.org/files/mimiciii/1.4/ADMISSIONS.csv.gz`, relative to this folder.
