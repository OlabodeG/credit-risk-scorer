"""Lightweight web service for the credit default risk scorer (FastAPI, no Gradio).
Run: uvicorn main:app --host 0.0.0.0 --port 8000     then open http://127.0.0.1:8000
"""
import os, time
from collections import defaultdict, deque
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Any, Dict, List, Optional
from scorer import Scorer

MODEL_DIR = os.environ.get("MODEL_DIR", "model")
scorer = Scorer(MODEL_DIR)
META = scorer.meta
RAW = META["raw_columns"]
UNKNOWN = "(unknown)"

FRIENDLY = {
    "AMT_INCOME_TOTAL": ("Annual income", ""),
    "AMT_CREDIT": ("Loan amount", ""),
    "AMT_ANNUITY": ("Loan instalment (annuity)", "Regular repayment amount"),
    "AMT_GOODS_PRICE": ("Price of the goods being financed", ""),
    "CNT_CHILDREN": ("Number of children", ""),
    "CNT_FAM_MEMBERS": ("Family members", "Including the applicant"),
    "EXT_SOURCE_1": ("External risk score 1 (0 to 1)", "Higher means safer. Leave blank if unknown"),
    "EXT_SOURCE_2": ("External risk score 2 (0 to 1)", "Higher means safer. Leave blank if unknown"),
    "EXT_SOURCE_3": ("External risk score 3 (0 to 1)", "Higher means safer. Leave blank if unknown"),
    "OWN_CAR_AGE": ("Age of own car (years)", "Blank if no car"),
    "REGION_POPULATION_RELATIVE": ("Region population (relative)", "Population of the region relative to the country"),
    "REGION_RATING_CLIENT": ("Region rating (1 to 3)", ""),
}
BASIC_ORDER = ["DAYS_BIRTH", "DAYS_EMPLOYED", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
               "CNT_CHILDREN", "CNT_FAM_MEMBERS", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]


def build_fields():
    """One entry per input box: (column, kind, label, info)."""
    present = [c for c in RAW if c != "FLAG_MOBIL"]
    fields, used = [], set()

    def add(c, kind, label, info=""):
        fields.append(dict(col=c, kind=kind, label=label, info=info))
        used.add(c)

    def rng_info(c, base=""):
        r = META["typical_range"].get(c)
        extra = f"Typical: {r[0]:,.3g} to {r[1]:,.3g}" if r else ""
        return (base + ". " if base and extra else base) + extra

    for c in BASIC_ORDER:
        if c not in present:
            continue
        if c == "DAYS_BIRTH":
            add(c, "age", "Age (years)")
        elif c == "DAYS_EMPLOYED":
            add(c, "employed_years", "Years in current job", "Ignored if 'not in employment' is ticked")
        else:
            lab, inf = FRIENDLY.get(c, (c, ""))
            add(c, "num", lab, rng_info(c, inf))
    for c in present:                                  # text columns become drop-downs
        if c in META["cat_raw"] and c not in used:
            add(c, "cat", c.replace("_", " ").title())
    basic_n = len(fields)
    for c in present:                                  # everything else goes in "advanced"
        if c in used:
            continue
        if c.startswith("DAYS_"):
            add(c, "years_ago", c.replace("DAYS_", "").replace("_", " ").title() + " (years ago)",
                "Leave blank for a typical value")
        else:
            lab, inf = FRIENDLY.get(c, (c.replace("_", " ").title(), ""))
            add(c, "num", lab, rng_info(c, inf) or "Leave blank for a typical value")
    return fields, basic_n




FIELDS, BASIC_N = build_fields()


def to_applicant(values, not_employed):
    """Convert the form (friendly units) into raw column values."""
    a = {}
    for f, v in zip(FIELDS, values):
        c, k = f["col"], f["kind"]
        blank = v is None or v == "" or v == UNKNOWN
        if k == "age":
            a[c] = None if blank else -float(v) * 365
        elif k == "employed_years":
            a[c] = 365243 if not_employed else (None if blank else -float(v) * 365)
        elif k == "years_ago":
            a[c] = None if blank else -float(v) * 365
        elif k == "cat":
            a[c] = None if blank else v
        else:
            a[c] = None if blank else float(v)
    return a





def typical_values():
    """Typical applicant, in the friendly units the form uses."""
    out = {}
    for f in FIELDS:
        v = META["defaults"].get(f["col"]); k = f["kind"]
        if v is None:
            out[f["col"]] = None
        elif k in ("age", "years_ago", "employed_years"):
            out[f["col"]] = round(abs(float(v)) / 365, 1) if abs(float(v)) < 300000 else None
        elif k == "cat":
            out[f["col"]] = v
        else:
            out[f["col"]] = round(float(v), 4)
    return out


app = FastAPI(title="Credit default risk scorer")
origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",")]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])

_hits = defaultdict(deque)
def _limit(ip, n=30, per=60):
    now = time.time(); q = _hits[ip]
    while q and now - q[0] > per: q.popleft()
    if len(q) >= n: raise HTTPException(429, "Too many requests, please wait a minute.")
    q.append(now)


class Req(BaseModel):
    values: Dict[str, Any]
    not_employed: bool = False


@app.get("/api/fields")
def api_fields():
    for_cat = {f["col"]: [UNKNOWN] + META["cat_levels"][f["col"]] for f in FIELDS if f["kind"] == "cat"}
    return dict(fields=FIELDS, basic_n=BASIC_N, levels=for_cat, typical=typical_values(), metrics=META["metrics"])


@app.post("/api/score")
def api_score(req: Req, request: Request):
    _limit(request.client.host if request.client else "x")
    cols = [f["col"] for f in FIELDS]
    vals = [req.values.get(c) for c in cols]
    for f, v in zip(FIELDS, vals):
        if f["kind"] != "cat" and v not in (None, ""):
            try: float(v)
            except (TypeError, ValueError): raise HTTPException(400, f"{f['label']} must be a number")
    res = scorer.score_one(to_applicant(vals, req.not_employed))
    return res


from churn_api import router as churn_router
app.include_router(churn_router)


@app.get("/churn")
def churn_page(): return FileResponse("static/churn.html")


@app.get("/health")
def health(): return {"ok": True}


@app.get("/")
def index(): return FileResponse("static/index.html")
