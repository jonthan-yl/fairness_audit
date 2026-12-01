"""Step 1: build the cohort.

Discharge summaries (MIMIC-III NOTEEVENTS) joined to ADMISSIONS for a 30-day unplanned readmission label.
Our local copy of NOTEEVENTS.csv.gz is a partial download, so we read rows until the stream ends.
"""
import csv, gzip, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]          # course folder
OUT = Path(__file__).resolve().parents[1] / "data"
csv.field_size_limit(10**9)


def read_notes(path):
    rows = []
    try:
        with gzip.open(path, "rt", errors="ignore", newline="") as f:
            r = csv.reader(f)
            header = next(r)
            for row in r:
                if len(row) == len(header):
                    rows.append(row)
    except (EOFError, gzip.BadGzipFile):
        pass  # truncated archive: keep everything read so far
    df = pd.DataFrame(rows, columns=header)
    return df[df.CATEGORY == "Discharge summary"]


def main():
    notes = read_notes(ROOT / "NOTEEVENTS.csv.gz")
    notes = notes[notes.HADM_ID != ""].copy()
    notes["HADM_ID"] = notes.HADM_ID.astype(int)
    notes["SUBJECT_ID"] = notes.SUBJECT_ID.astype(int)
    # one summary per admission: keep the longest "Report"
    notes["len"] = notes.TEXT.str.len()
    notes = notes.sort_values("len").groupby("HADM_ID").tail(1)

    adm = pd.read_csv(ROOT / "physionet.org/files/mimiciii/1.4/ADMISSIONS.csv.gz",
                      parse_dates=["ADMITTIME", "DISCHTIME"])
    adm = adm.sort_values(["SUBJECT_ID", "ADMITTIME"])
    adm["NEXT_ADMIT"] = adm.groupby("SUBJECT_ID").ADMITTIME.shift(-1)
    adm["NEXT_TYPE"] = adm.groupby("SUBJECT_ID").ADMISSION_TYPE.shift(-1)
    gap = (adm.NEXT_ADMIT - adm.DISCHTIME).dt.total_seconds() / 86400
    adm["READMIT30"] = ((gap <= 30) & (adm.NEXT_TYPE != "ELECTIVE")).astype(int)

    df = notes.merge(adm[["HADM_ID", "ADMISSION_TYPE", "INSURANCE", "ETHNICITY",
                          "HOSPITAL_EXPIRE_FLAG", "READMIT30", "DISCHTIME"]], on="HADM_ID")
    n0 = len(df)
    df = df[(df.HOSPITAL_EXPIRE_FLAG == 0) & (df.ADMISSION_TYPE != "NEWBORN")]
    df["SEX"] = df.TEXT.str.extract(r"Sex:\s*([MF])\b", expand=False)
    # no "Sex:" header: infer from pronoun counts
    he = df.TEXT.str.count(r"(?i)\b(?:he|his|him)\b")
    she = df.TEXT.str.count(r"(?i)\b(?:she|her|hers)\b")
    df["SEX"] = df.SEX.fillna(pd.Series(np.where(he > she, "M", "F"), index=df.index))
    eth = df.ETHNICITY.fillna("")
    df["RACE"] = "Other/Unknown"
    df.loc[eth.str.startswith("WHITE"), "RACE"] = "White"
    df.loc[eth.str.startswith("BLACK"), "RACE"] = "Black"
    df.loc[eth.str.startswith("HISPANIC"), "RACE"] = "Hispanic"
    df.loc[eth.str.startswith("ASIAN"), "RACE"] = "Asian"
    df = df[["SUBJECT_ID", "HADM_ID", "TEXT", "SEX", "RACE", "INSURANCE", "ADMISSION_TYPE", "READMIT30"]]
    df.reset_index(drop=True).to_parquet(OUT / "cohort.parquet")

    print(f"admissions with a discharge summary: {n0}; after excluding deaths/newborns: {len(df)}")
    print("30-day unplanned readmission rate:", df.READMIT30.mean().round(3), f"({df.READMIT30.sum()} positives)")
    print(df.RACE.value_counts().to_dict(), df.SEX.value_counts(dropna=False).to_dict(),
          df.INSURANCE.value_counts().to_dict(), sep="\n")


if __name__ == "__main__":
    main()
