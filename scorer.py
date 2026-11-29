"""
Load the saved model and score applicants.

    from scorer import Scorer
    s = Scorer("model")
    s.score_one({"AMT_CREDIT": 450000, "AMT_INCOME_TOTAL": 180000, "DAYS_BIRTH": -12000, "EXT_SOURCE_2": 0.6})
    s.predict_df(dataframe_with_the_same_columns_as_train_csv)
"""
import json, os
import numpy as np
import pandas as pd
import lightgbm as lgb

from pipeline import make_features, apply_ext_models

# readable names for the features that usually matter most; anything else is shown with a tidied raw name
LABELS = {
    "EXT_SOURCE_1": "External risk score 1", "EXT_SOURCE_2": "External risk score 2", "EXT_SOURCE_3": "External risk score 3",
    "EXT_MEAN": "Average external score", "EXT_MIN": "Lowest external score", "EXT_MAX": "Highest external score",
    "FILL_MEAN": "Average external score (gaps filled in)", "FILL_MIN": "Lowest external score (gaps filled in)",
    "FILL_MAX": "Highest external score (gaps filled in)", "FILL_W": "Weighted external score (gaps filled in)",
    "EXT1_FILL": "External score 1 (gap filled in)", "EXT3_FILL": "External score 3 (gap filled in)",
    "EXT_1_PRED": "Estimated external score 1", "EXT_3_PRED": "Estimated external score 3",
    "AGE_YEARS": "Age (years)", "DAYS_BIRTH": "Age", "YEARS_TO_PAY": "Years needed to repay",
    "CREDIT_TERM": "Instalment as share of loan", "CREDIT_INCOME": "Loan as multiple of income",
    "ANNUITY_INCOME": "Instalment as share of income", "AMT_CREDIT": "Loan amount", "AMT_ANNUITY": "Loan instalment",
    "AMT_INCOME_TOTAL": "Income", "AMT_GOODS_PRICE": "Price of goods financed", "DAYS_EMPLOYED": "Time in current job",
    "EMPLOYED_AGE": "Share of life employed", "DAYS_EMPLOYED_ANOM": "Not in employment (pensioner/unemployed)",
    "DAYS_ID_PUBLISH": "Time since ID issued", "DAYS_REGISTRATION": "Time since registration",
    "DAYS_LAST_PHONE_CHANGE": "Time since phone change", "CODE_GENDER": "Gender", "NAME_EDUCATION_TYPE": "Education",
    "NAME_CONTRACT_TYPE": "Loan type", "OCCUPATION_TYPE": "Occupation", "ROW_NMISS": "Number of blank fields",
    "AGE_AT_PAYOFF": "Age when loan is repaid", "LEFTOVER_INCOME": "Income left after instalments",
}


def nice(name):
    return LABELS.get(name, name.replace("_", " ").title())


class Scorer:
    def __init__(self, model_dir="model"):
        self.dir = model_dir
        self.meta = json.load(open(os.path.join(model_dir, "meta.json")))
        m = self.meta
        self.boosters = [lgb.Booster(model_file=os.path.join(model_dir, f)) for f in m["lgb_files"]]
        self.ext = {t: [lgb.Booster(model_file=os.path.join(model_dir, f)) for f in files]
                    for t, files in m["ext_files"].items()}
        self.feats = m["feats"]

    # ------------------------------------------------------------ preparing input
    def _prepare(self, df, fill_defaults=False):
        """Turn raw applicant rows (same columns as train.csv) into the model's feature table."""
        m = self.meta
        d = pd.DataFrame(index=df.index)
        for c in m["raw_columns"]:
            s = df[c] if c in df.columns else pd.Series(np.nan, index=df.index)
            if c in m["numeric_raw"]:
                s = pd.to_numeric(s, errors="coerce")
            else:
                s = s.astype(object).where(s.isin(m["cat_levels"][c]), np.nan)   # unseen category -> blank
            d[c] = s
        if fill_defaults:
            for c, v in m["defaults"].items():
                if v is not None and c in d:
                    d[c] = d[c].fillna(v)
        d = make_features(d)
        d = apply_ext_models(d, self.ext, m["ext_use"], m["ext_cats"])
        for c, levels in m["cat_levels"].items():
            d[c] = d[c].astype(pd.CategoricalDtype(levels))
        return d[self.feats]

    # ------------------------------------------------------------ scoring
    def predict_df(self, df, fill_defaults=False):
        """Estimated default probability for every row of a table shaped like train.csv."""
        X = self._prepare(df, fill_defaults)
        return np.mean([b.predict(X) for b in self.boosters], axis=0)

    def _band(self, p):
        m = self.meta
        pct = float(np.searchsorted(m["score_quantiles"], p, side="right") - 1)
        pct = min(max(pct, 0.0), 99.0) + 0.5           # share of past applicants scoring lower (approx.)
        decile = int(min(9, np.searchsorted(m["decile_edges"][1:-1], p, side="right")))
        band = "Low risk" if decile <= 4 else ("Medium risk" if decile <= 7 else "High risk")
        return pct, decile, band

    def score_one(self, applicant, top_k=6):
        """
        applicant: dict of raw columns (e.g. {"AMT_CREDIT": 450000, "DAYS_BIRTH": -12000, ...}).
        Missing or None fields use typical values from the training data, except columns that are mostly
        blank in the real data (such as EXT_SOURCE_1), which stay blank.
        """
        row = pd.DataFrame([{k: (np.nan if v is None else v) for k, v in applicant.items()}])
        X = self._prepare(row, fill_defaults=True)
        p = float(np.mean([b.predict(X) for b in self.boosters]))
        pct, decile, band = self._band(p)

        contrib = np.mean([b.predict(X, pred_contrib=True) for b in self.boosters], axis=0)[0][:-1]
        order = [i for i in np.argsort(-np.abs(contrib)) if self.feats[i] != "DAYS_BIRTH"][:top_k]  # AGE_YEARS covers age
        drivers = []
        for i in order:
            f = self.feats[i]
            v = X.iloc[0, i]
            if pd.isna(v):
                shown = "blank"
            elif f in self.meta["cat_levels"]:
                shown = str(v)
            elif f.startswith("DAYS_") and f != "DAYS_EMPLOYED_ANOM":
                shown = f"{abs(float(v)) / 365:,.1f} years"
            else:
                shown = f"{float(v):,.3g}"
            drivers.append(dict(feature=f, label=nice(f), value=shown, effect=float(contrib[i]),
                                direction="raises risk" if contrib[i] > 0 else "lowers risk"))
        dr = self.meta["deciles"][decile]["default_rate"]
        return dict(probability=p, percentile=pct, decile=decile + 1, band=band,
                    band_default_rate=float(dr), drivers=drivers)
