"""
Shared feature code, used both by train.py (whole tables) and by scorer.py (one applicant).

Keeping this in one place guarantees that an applicant typed into the demo goes through exactly the
same steps as the rows the model was trained on.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
try:
    from sklearn.model_selection import KFold
except ImportError:  # only needed for training
    KFold = None

# LightGBM settings (found with Optuna in the competition run)
LGB_PARAMS = dict(objective="binary", metric="auc", learning_rate=0.02, num_leaves=22, min_child_samples=44,
                  feature_fraction=0.205, bagging_fraction=0.786, bagging_freq=1, lambda_l1=0.0774,
                  lambda_l2=23.65, min_split_gain=0.41, cat_smooth=37.6, max_bin=255, min_data_per_group=50,
                  verbose=-1, n_jobs=2)

# small regressor that guesses a missing EXT_SOURCE value from the other columns
EXT_PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_child_samples=50,
                  feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1,
                  n_jobs=2, seed=1)
EXT_TARGETS = ("EXT_SOURCE_1", "EXT_SOURCE_3")


def make_features(d):
    """Ratios, EXT_SOURCE combinations and missing counts. No TARGET is used anywhere."""
    d = d.copy()
    # 365243 in DAYS_EMPLOYED is a placeholder code (not 1000 years of work): make it missing + keep a flag
    d["DAYS_EMPLOYED_ANOM"] = (d.DAYS_EMPLOYED == 365243).astype(int)
    d["DAYS_EMPLOYED"] = d.DAYS_EMPLOYED.replace(365243, np.nan)

    # the three outside risk scores are the strongest signals: combine them in many ways
    ex = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    e = d[ex]
    d["EXT_MEAN"], d["EXT_MIN"], d["EXT_MAX"] = e.mean(axis=1), e.min(axis=1), e.max(axis=1)
    d["EXT_STD"], d["EXT_PROD"] = e.std(axis=1), e.prod(axis=1)
    d["EXT_W"] = 1*d.EXT_SOURCE_1 + 2*d.EXT_SOURCE_2 + 3*d.EXT_SOURCE_3
    d["EXT_NMISS"] = e.isna().sum(axis=1)
    d["EXT12"], d["EXT13"], d["EXT23"] = d.EXT_SOURCE_1*d.EXT_SOURCE_2, d.EXT_SOURCE_1*d.EXT_SOURCE_3, d.EXT_SOURCE_2*d.EXT_SOURCE_3
    d["EXT_D12"], d["EXT_D13"], d["EXT_D23"] = d.EXT_SOURCE_1-d.EXT_SOURCE_2, d.EXT_SOURCE_1-d.EXT_SOURCE_3, d.EXT_SOURCE_2-d.EXT_SOURCE_3
    d["EXT_RATIO_2_3"] = d.EXT_SOURCE_2/(d.EXT_SOURCE_3+1e-3)

    # money ratios: can the person afford the loan?
    d["CREDIT_INCOME"] = d.AMT_CREDIT/d.AMT_INCOME_TOTAL
    d["ANNUITY_INCOME"] = d.AMT_ANNUITY/d.AMT_INCOME_TOTAL
    d["CREDIT_TERM"] = d.AMT_ANNUITY/d.AMT_CREDIT
    d["CREDIT_GOODS"] = d.AMT_CREDIT/d.AMT_GOODS_PRICE
    d["GOODS_DIFF"] = d.AMT_CREDIT - d.AMT_GOODS_PRICE
    d["ANNUITY_GOODS"] = d.AMT_ANNUITY/d.AMT_GOODS_PRICE
    d["INCOME_PER_PERSON"] = d.AMT_INCOME_TOTAL/d.CNT_FAM_MEMBERS
    d["INCOME_PER_CHILD"] = d.AMT_INCOME_TOTAL/(d.CNT_CHILDREN+1)
    d["INCOME_LOG"] = np.log1p(d.AMT_INCOME_TOTAL)
    d["YEARS_TO_PAY"] = d.AMT_CREDIT/d.AMT_ANNUITY
    d["LEFTOVER_INCOME"] = d.AMT_INCOME_TOTAL - d.AMT_ANNUITY*12
    d["LEFTOVER_PER_PERSON"] = d.LEFTOVER_INCOME/d.CNT_FAM_MEMBERS
    d["CHILD_RATIO"] = d.CNT_CHILDREN/d.CNT_FAM_MEMBERS
    d["INCOME_ROUND"] = (d.AMT_INCOME_TOTAL % 10000 == 0).astype(int)

    # age / time ratios
    d["AGE_YEARS"] = -d.DAYS_BIRTH/365
    d["AGE_AT_PAYOFF"] = d.AGE_YEARS + d.YEARS_TO_PAY
    d["EMPLOYED_AGE"] = d.DAYS_EMPLOYED/d.DAYS_BIRTH
    d["REG_AGE"] = d.DAYS_REGISTRATION/d.DAYS_BIRTH
    d["ID_AGE"] = d.DAYS_ID_PUBLISH/d.DAYS_BIRTH
    d["PHONE_AGE"] = d.DAYS_LAST_PHONE_CHANGE/d.DAYS_BIRTH
    d["CAR_AGE_RATIO"] = d.OWN_CAR_AGE/d.DAYS_BIRTH
    d["DOC_CHANGE_SUM"] = d.DAYS_REGISTRATION + d.DAYS_ID_PUBLISH + d.DAYS_LAST_PHONE_CHANGE

    # crosses between outside scores and other things
    d["EXT2_CREDIT"] = d.EXT_SOURCE_2*d.AMT_CREDIT
    d["EXT3_AGE"] = d.EXT_SOURCE_3*d.AGE_YEARS
    d["EXT_MEAN_CREDIT_TERM"] = d.EXT_MEAN*d.CREDIT_TERM
    d["EXT_MEAN_AGE"] = d.EXT_MEAN*d.AGE_YEARS
    d["EXT_MEAN_INCOME"] = d.EXT_MEAN*d.INCOME_LOG
    d["EXT_MEAN_EMP"] = d.EXT_MEAN*d.EMPLOYED_AGE

    d["BUREAU_TOTAL"] = d[[c for c in d if c.startswith("AMT_REQ_CREDIT_BUREAU")]].sum(axis=1, min_count=1)
    d["ROW_NMISS"] = d.isna().sum(axis=1)
    d["REGION_X_RATING"] = d.REGION_POPULATION_RELATIVE*d.REGION_RATING_CLIENT
    return d


# ------------------------------------------------------------------ recovering missing EXT_SOURCE values
def _ext_inputs(al):
    return [c for c in al if "EXT" not in c and c not in ("SK_ID_CURR", "ROW_NMISS")]


def _ext_matrix(d, use, cats):
    X = d[use].copy()
    for c in use:
        if c in cats:
            X[c] = X[c].astype(pd.CategoricalDtype(cats[c]))
    return X


def add_fill_features(al):
    """Features built from the filled-in EXT_SOURCE values."""
    al["EXT1_FILL"] = al.EXT_SOURCE_1.fillna(al.EXT_1_PRED)
    al["EXT3_FILL"] = al.EXT_SOURCE_3.fillna(al.EXT_3_PRED)
    f3 = al[["EXT1_FILL", "EXT_SOURCE_2", "EXT3_FILL"]]
    al["FILL_MEAN"], al["FILL_MIN"], al["FILL_MAX"] = f3.mean(axis=1), f3.min(axis=1), f3.max(axis=1)
    al["FILL_PROD"] = f3.prod(axis=1)
    al["FILL_W"] = al.EXT1_FILL + 2*al.EXT_SOURCE_2 + 3*al.EXT3_FILL
    al["FILL_MEAN_AGE"] = al.FILL_MEAN*al.AGE_YEARS
    al["FILL_MEAN_TERM"] = al.FILL_MEAN*al.CREDIT_TERM
    return al


def fit_ext_models(al, rounds=400, patience=50):
    """
    Train the EXT_SOURCE_1 / EXT_SOURCE_3 regressors on every row where the score is known (never uses TARGET).
    Known rows get an out-of-fold prediction; blank rows get the average of the 4 fold models.
    Adds the *_PRED and *_FILL columns to `al` in place and returns the fitted models.
    """
    use = _ext_inputs(al)
    cats = {c: sorted(al[c].dropna().unique().tolist()) for c in use if not pd.api.types.is_numeric_dtype(al[c])}
    X = _ext_matrix(al, use, cats)
    models = {}
    for t in EXT_TARGETS:
        known = al[t].notna().values
        idx = np.where(known)[0]
        miss = np.where(~known)[0]
        pr = np.zeros(len(al))
        boosters = []
        for a, b in KFold(4, shuffle=True, random_state=1).split(idx):
            m = lgb.train(EXT_PARAMS, lgb.Dataset(X.iloc[idx[a]], al[t].values[idx[a]]), rounds,
                          valid_sets=[lgb.Dataset(X.iloc[idx[b]], al[t].values[idx[b]])],
                          callbacks=[lgb.early_stopping(patience, verbose=False)])
            pr[idx[b]] = m.predict(X.iloc[idx[b]], num_iteration=m.best_iteration)
            pr[miss] += m.predict(X.iloc[miss], num_iteration=m.best_iteration)/4
            boosters.append(m)
        al["EXT_" + t[-1] + "_PRED"] = pr
        models[t] = boosters
    add_fill_features(al)
    return models, use, cats


def apply_ext_models(d, models, use, cats):
    """Same step for new applicants: guess the EXT_SOURCE values with the saved regressors."""
    X = _ext_matrix(d, use, cats)
    for t, boosters in models.items():
        d["EXT_" + t[-1] + "_PRED"] = np.mean([m.predict(X) for m in boosters], axis=0)
    add_fill_features(d)
    return d
