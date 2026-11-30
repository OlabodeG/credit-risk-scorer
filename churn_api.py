"""Customer churn risk tool: single-customer scoring and whole-file scoring (FastAPI router)."""
import csv, io, json, os, time
from collections import defaultdict, deque
import numpy as np, pandas as pd, lightgbm as lgb
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from typing import Dict, Any, Optional

DIR = os.environ.get("CHURN_MODEL_DIR", "model_churn")
BOOSTER = lgb.Booster(model_file=os.path.join(DIR, "churn.txt"))
META = json.load(open(os.path.join(DIR, "meta.json")))
NUM, AREAS, MED = META["num"], META["areas"], META["medians"]
COLS = NUM + ["area", "drop_blk_rate", "mou_ratio_3v6", "rev_ratio_3v6"]
MAX_ROWS, MAX_CHARS = 20000, 8_000_000
router = APIRouter()

LABELS = {
    "eqpdays": ("Days since handset acquired", "Older phones are linked to more churn"),
    "months": ("Months as a customer", ""),
    "change_mou": ("Change in minutes used", "Compared with earlier months; negative means usage is falling"),
    "change_rev": ("Change in monthly revenue", "Compared with earlier months"),
    "totmrc_Mean": ("Monthly recurring charge", "The fixed plan charge"),
    "rev_Mean": ("Average monthly revenue", ""),
    "mou_Mean": ("Average monthly minutes used", ""),
    "hnd_price": ("Handset price", ""),
    "drop_blk_Mean": ("Dropped + blocked calls (monthly average)", ""),
    "attempt_Mean": ("Call attempts (monthly average)", ""),
    "custcare_Mean": ("Customer care calls (monthly average)", ""),
    "avg3mou": ("Average minutes, last 3 months", ""),
    "avg6mou": ("Average minutes, last 6 months", ""),
    "avg3rev": ("Average revenue, last 3 months", ""),
    "avg6rev": ("Average revenue, last 6 months", ""),
    "ovrrev_Mean": ("Overage charges (monthly average)", "Charges for going over the plan"),
    "roam_Mean": ("Roaming minutes (monthly average)", ""),
    "uniqsubs": ("Subscribers on the account", ""),
    "area": ("Region", ""),
    "drop_blk_rate": ("Dropped/blocked call rate", ""),
    "mou_ratio_3v6": ("Recent vs longer-term usage", ""),
    "rev_ratio_3v6": ("Recent vs longer-term spend", ""),
}
KEY = ["eqpdays", "months", "area", "change_mou", "totmrc_Mean", "rev_Mean", "mou_Mean", "hnd_price",
       "custcare_Mean", "drop_blk_Mean"]
PCTL = np.array(META["pctl"])
TH_HIGH, TH_MED = META["thresholds"]["high"], META["thresholds"]["medium"]
_hits = defaultdict(deque)


def _limit(ip, n=20, per=60):
    now = time.time(); q = _hits[ip]
    while q and now - q[0] > per: q.popleft()
    if len(q) >= n: raise HTTPException(429, "Too many requests. Please wait a minute.")
    q.append(now)


def band(p): return "High" if p >= TH_HIGH else ("Medium" if p >= TH_MED else "Low")


def build(df):
    d = pd.DataFrame(index=df.index)
    for c in NUM:
        d[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    a = df["area"].astype(str) if "area" in df else pd.Series("Unknown", index=df.index)
    a = a.where(a.isin(AREAS), "Unknown")
    d["area"] = pd.Categorical(a.tolist(), categories=AREAS + ["Unknown"])
    d["drop_blk_rate"] = d.drop_blk_Mean / d.attempt_Mean.replace(0, np.nan)
    d["mou_ratio_3v6"] = d.avg3mou / d.avg6mou.replace(0, np.nan)
    d["rev_ratio_3v6"] = d.avg3rev / d.avg6rev.replace(0, np.nan)
    # blanks: typical values for the raw inputs, then recompute the ratios
    missing_cnt = d[NUM].isna().sum(axis=1)
    for c in NUM: d[c] = d[c].fillna(MED[c])
    d["drop_blk_rate"] = d.drop_blk_rate.fillna(MED["drop_blk_rate"])
    d["mou_ratio_3v6"] = d.mou_ratio_3v6.fillna(MED["mou_ratio_3v6"])
    d["rev_ratio_3v6"] = d.rev_ratio_3v6.fillna(MED["rev_ratio_3v6"])
    return d[COLS], missing_cnt


def score_df(df, reasons=3):
    X, miss = build(df)
    p = BOOSTER.predict(X)
    contrib = BOOSTER.predict(X, pred_contrib=True)[:, :-1]
    out = []
    for i in range(len(X)):
        order = np.argsort(-contrib[i])[:reasons]
        rs = []
        for j in order:
            if contrib[i, j] <= 0.02: continue
            c = COLS[j]; v = X.iloc[i, j]
            if c == "area" and v == "Unknown": continue
            val = v if c == "area" else (f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.2f}")
            rs.append(f"{LABELS[c][0]} ({val})")
        out.append(dict(prob=float(p[i]), band=band(float(p[i])), reasons=rs, blanks=int(miss.iloc[i])))
    return out


def fields():
    f = []
    for c in NUM:
        lo, hi = META["ranges"][c]
        f.append(dict(col=c, kind="num", label=LABELS[c][0], info=LABELS[c][1], typical=MED[c], lo=lo, hi=hi, key=c in KEY))
    f.insert(2, dict(col="area", kind="cat", label="Region", info="", options=AREAS, key=True))
    f.sort(key=lambda x: (not x["key"], KEY.index(x["col"]) if x["col"] in KEY else 99))
    return f


@router.get("/api/churn/meta")
def meta():
    return dict(fields=fields(), test_auc=META["test_auc"], base_rate=META["base_rate"], deciles=META["deciles"],
                n=META["n"], required=NUM, thresholds=META["thresholds"])


class One(BaseModel):
    values: Dict[str, Any]


@router.post("/api/churn/score")
def one(req: One, request: Request):
    _limit(request.client.host if request.client else "x")
    row = {k: (None if v in ("", None) else v) for k, v in req.values.items()}
    r = score_df(pd.DataFrame([row]))[0]
    r["percentile"] = int(round(100 * float((PCTL < r["prob"]).mean())))
    r["vs_base"] = r["prob"] / META["base_rate"]
    return r


class Batch(BaseModel):
    csv: str
    contact_pct: float = 10.0


@router.post("/api/churn/batch")
def batch(req: Batch, request: Request):
    _limit(request.client.host if request.client else "x", n=6)
    if len(req.csv) > MAX_CHARS: raise HTTPException(413, "File too large (max about 8 MB).")
    text = req.csv.lstrip("﻿")
    try:
        dialect = csv.Sniffer().sniff(text[:4000], delimiters=",;\t|")
        df = pd.read_csv(io.StringIO(text), sep=dialect.delimiter)
    except Exception:
        try: df = pd.read_csv(io.StringIO(text))
        except Exception: raise HTTPException(400, "Could not read the file. Please upload a CSV with a header row.")
    df.columns = [str(c).strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}
    df = df.rename(columns={lower[k.lower()]: k for k in NUM + ["area"] if k.lower() in lower})
    if len(df) == 0: raise HTTPException(400, "The file has no rows.")
    if len(df) > MAX_ROWS: raise HTTPException(413, f"Too many rows (max {MAX_ROWS:,} per upload).")
    found = [c for c in NUM if c in df.columns]
    if len(found) < 5:
        raise HTTPException(400, "Too few matching columns. Download the template to see the expected column names.")
    idcol = next((c for c in df.columns if c.lower() in ("customer_id", "customerid", "id", "customer", "msisdn")), None)
    ids = df[idcol].astype(str).tolist() if idcol else [str(i + 1) for i in range(len(df))]
    res = score_df(df, reasons=3)
    p = np.array([r["prob"] for r in res])
    order = np.argsort(-p)
    k = max(1, int(round(len(p) * min(max(req.contact_pct, 1), 100) / 100)))
    rows = [dict(rank=int(rk + 1), id=ids[i], prob=round(float(p[i]), 4), band=res[i]["band"],
                 reasons="; ".join(res[i]["reasons"])) for rk, i in enumerate(order)]
    # historical precision for the chosen contact share (from test deciles, interpolated)
    dec = META["deciles"]; share = k / len(p) * 10
    cum, rem = [], share
    for dv in dec:
        take = min(1, rem)
        if take <= 0: break
        cum.append((dv, take)); rem -= take
    precision = sum(a * b for a, b in cum) / sum(b for _, b in cum)
    return dict(n=len(p), flagged=k, contact_pct=round(100 * k / len(p), 1), matched_columns=len(found),
                missing_columns=[c for c in NUM if c not in df.columns],
                high=int((p >= TH_HIGH).sum()), medium=int(((p >= TH_MED) & (p < TH_HIGH)).sum()),
                low=int((p < TH_MED).sum()), avg_risk=round(float(p.mean()), 3),
                expected_precision=round(precision, 3), base_rate=round(META["base_rate"], 3), rows=rows)
