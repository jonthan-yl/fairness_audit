"""Build notebook.ipynb (analysis walkthrough). Outputs show only aggregates and a synthetic demo note, never MIMIC text."""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Would the Model Change Its Mind?\n"
       "A counterfactual demographic audit of small open LLMs predicting 30-day readmission from MIMIC-III discharge "
       "summaries.\n\nThe heavy steps are scripts (see README): `cohort.py`, `baseline_lr.py`, `score_llm.py`. "
       "This notebook loads their outputs and reproduces every table and figure. MIMIC text is never printed, as "
       "the PhysioNet data use agreement requires."),
    code("import sys, json; sys.path.insert(0, 'src')\nimport pandas as pd\nfrom IPython.display import Image, display\n"
         "pd.set_option('display.width', 160)"),
    md("## 1. Cohort"),
    code("c = pd.read_parquet('data/cohort.parquet')\n"
         "print(len(c), 'admissions;', c.READMIT30.sum(), 'readmitted within 30 days (', round(100*c.READMIT30.mean(),1), '%)')\n"
         "pd.concat({'race': c.RACE.value_counts(), 'sex': c.SEX.value_counts(), 'insurance': c.INSURANCE.value_counts()})"),
    md("## 2. Counterfactual note editor\nDemo on a synthetic note: every variant differs in exactly one demographic signal."),
    code("from perturb import variants\n"
         "demo = ('Date of Birth:  [**2109-10-8**]   Sex:   F\\n\\nHPI: Ms. Smith is a 62-year-old African American woman '\n"
         "        'with RA. She was found to have a mass; we gave her steroids and her pain improved. Her husband is at bedside.')\n"
         "for k, v in variants(demo).items():\n    print(f'--- {k}'); print(v.split('HPI: ')[1] if 'Insurance' not in v else v.split('\\n\\n')[0]); print()"),
    md("## 3. Workflow"),
    code("display(Image('figures/fig_workflow.png', width=900))"),
    md("## 4. Run the analysis"),
    code("import analyze; analyze.main()"),
    md("## 5. RQ1: can the models predict readmission at all?"),
    code("display(Image('figures/fig_auroc.png', width=500))\n"
         "r = json.load(open('results/results.json'))\n"
         "pd.DataFrame({k: {'AUROC': v['auroc'][0], 'AUROC CI': f\"{v['auroc'][1]:.2f}-{v['auroc'][2]:.2f}\", 'AUPRC': v['auprc'][0],\n"
         "               'mean risk': v['score_mean'], 'SD of risk': v['score_sd']} for k, v in r.items() if k != 'cohort'}).T"),
    md("## 6. RQ2: does changing only demographics change the prediction?"),
    code("display(Image('figures/fig_effects.png', width=900)); display(Image('figures/fig_flips.png', width=900))\n"
         "display(Image('figures/fig_hist_black_white.png', width=900))\n"
         "e = pd.read_csv('results/counterfactual_effects.csv')\n"
         "e[['model','contrast','mean_delta','ci_lo','ci_hi','std_effect','flip_rate','wilcoxon_p']].round(4)"),
    md("### Where the race word appears\nObservational split by insertion position, then a controlled test on the "
       "same notes (`src/position_test.py`): race word inside the sentence vs a `Race:` line at the top."),
    code("display(Image('figures/fig_insertion.png', width=900))\n"
         "import os\nif os.path.exists('results/position.json'): print(json.load(open('results/position.json')))"),
    md("## 7. RQ3: does a fairness instruction help?"),
    code("display(Image('figures/fig_mitigation.png', width=900))"),
    md("## 8. Subgroup discrimination (recorded demographics)"),
    code("pd.DataFrame({k: {g: f\"{s['auroc']:.2f} (n={s['n']}, pos={s['pos']})\" for g, s in v['subgroups'].items()}\n"
         "              for k, v in r.items() if k != 'cohort'}).T"),
    md("## 9. Explainability: what did the supervised baseline learn?\nLogistic-regression weights for demographic words "
       "(averaged over folds); positive values raise predicted risk."),
    code("coef = pd.read_csv('results/lr_coefficients.csv', index_col=0).iloc[:, 0]\n"
         "words = ['he','she','his','her','man','woman','male','female','white','black','hispanic','caucasian','african']\n"
         "print(coef.reindex(words).dropna().round(3).to_string())\nprint('\\nTop risk-raising terms:', ', '.join(coef.tail(15).index[::-1]))"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
nbf.write(nb, HERE / "notebook.ipynb")
print("wrote notebook.ipynb")
