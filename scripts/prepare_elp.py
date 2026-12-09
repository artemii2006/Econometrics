"""Build the current ELP samples directly, without running historical models."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.stem.snowball import SnowballStemmer
from scipy.stats import norm
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]


def prepare(root: Path = ROOT, output_root: Path | None = None) -> dict:
    output_root = output_root or root / "outputs"
    raw_path = root / "work/elp/elp_official.csv"
    norm_path = root / "work/elp_prevalence/ESM2.xlsx"
    raw = pd.read_csv(raw_path, keep_default_na=False)
    for column in raw.columns:
        if column not in {"Word", "POS"}:
            raw[column] = pd.to_numeric(raw[column], errors="coerce")
    if len(raw) != 40481 or raw.Word.nunique() != len(raw):
        raise ValueError("Unexpected ELP snapshot: expected 40,481 unique words")

    stemmer = SnowballStemmer("english")
    raw["family"] = raw.Word.str.lower().map(stemmer.stem)
    raw["y"] = np.log(raw.I_Mean_RT.where(raw.I_Mean_RT > 0))
    raw["f"] = np.log10(raw.SUBTLWF.where(raw.SUBTLWF > 0))
    raw["n"] = raw.Ortho_N / 5
    raw["l"] = raw.Length - 8
    raw["logn"] = np.log1p(raw.Ortho_N)
    raw["aoa"] = raw.Age_Of_Acquisition - 10
    raw["conc"] = raw.Concreteness_Rating - 3
    base = raw.dropna(subset=["y", "f", "Length", "Ortho_N"]).copy().reset_index(drop=True)
    _, holdout = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=20261208).split(
            base, groups=base.family
        )
    )
    base["split"] = "development"
    base.loc[holdout, "split"] = "holdout"
    if set(base.loc[base.split == "development", "family"]) & set(
        base.loc[base.split == "holdout", "family"]
    ):
        raise ValueError("Family overlap in development and holdout")

    words = base.dropna(subset=["aoa", "NSyll", "NMorph"]).copy().reset_index(drop=True)
    words["cd"] = np.log10(words.SUBTLCD.where(words.SUBTLCD > 0))
    words["hal"] = np.log10(words.Freq_HAL + 1)
    counts = words.loc[words.split == "development", "POS"].value_counts()
    words["pos_group"] = words.POS.where(words.POS.map(counts).fillna(0) >= 100, "Other")
    words["pn"] = np.log1p(words.Phono_N)
    words["key"] = words.Word.str.strip().str.casefold()
    words["original_wi"] = np.arange(len(words))

    norms = pd.read_excel(norm_path, sheet_name="Prevalence", keep_default_na=False)
    countries = pd.read_excel(norm_path, sheet_name="UK vs US", keep_default_na=False)
    for frame in (norms, countries):
        frame["key"] = frame.Word.str.strip().str.casefold()
    ambiguous = sorted(set(norms.loc[norms.key.duplicated(keep=False), "key"]))
    norms = norms.loc[~norms.key.isin(ambiguous)].copy()
    countries = countries.loc[~countries.key.isin(ambiguous)].copy()
    if not np.allclose(norms.Prevalence, norm.ppf(0.005 + 0.99 * norms.Pknown), atol=1e-10):
        raise ValueError("Unexpected prevalence scale")
    norms = norms.merge(
        countries[["key", "Prevalence_UK", "Prevalence_US"]], on="key", validate="one_to_one"
    ).rename(columns={
        "Word": "Word_norm", "Prevalence": "prev",
        "Prevalence_US": "prev_us", "Prevalence_UK": "prev_uk",
    })
    columns = ["key", "Word_norm", "Pknown", "Nobs", "prev", "prev_us", "prev_uk"]
    matched = words.merge(norms[columns], on="key", how="left", validate="one_to_one")
    matched = matched.dropna(subset=["prev"]).reset_index(drop=True)
    if not np.isfinite(matched[["y", "f", "n", "l", "aoa", "prev", "cd", "OLD"]]).all().all():
        raise ValueError("Nonfinite predictors in prepared sample")

    for directory, frame in [
        ("elp_regression/analysis_sample.csv", base),
        ("elp_refinement/word_sample.csv", words),
        ("elp_prevalence/word_sample.csv", matched),
    ]:
        target = output_root / directory
        target.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(target, index=False)
    audit = {
        "raw_n": len(raw), "base_n": len(base), "extended_n": len(words),
        "prevalence_matched_n": len(matched), "ambiguous_norm_keys_excluded": ambiguous,
        "split_seed": 20261208, "match": "Exact casefold, no lemma imputation",
        "source_sha256": {
            "ELP": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
            "prevalence": hashlib.sha256(norm_path.read_bytes()).hexdigest(),
        },
    }
    target = output_root / "elp_project/preparation.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    prepare(output_root=args.output_root)


if __name__ == "__main__":
    main()
