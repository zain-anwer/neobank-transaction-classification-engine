"""Evaluation-only helper: provenance of synthetic (augmented) rows.

The augmented MoneyVis file back-fills 2010-2015 with synthetic rows that copy (and misspell) real merchants,
including merchants that first appear in the real data YEARS later. A model trained on those synthetic rows has seen
the future. To evaluate honestly, every synthetic row gets an `origin_date`: the first date its source description
appears in the REAL rows (exact cleaned match, else the best fuzzy match). A synthetic row may be used in a fit with
cutoff C only if origin_date < C. Synthetic rows with no real source are treated as available from the start.
Not used at inference time.
"""
import re
import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

EARLIEST = pd.Timestamp("1900-01-01")     # synthetic rows with no real source: available from the start


def _clean(text):
    text = re.sub(r"\d+", "", str(text).lower())
    text = re.sub(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def synthetic_origin_dates(df, date_col="Transaction Date", desc_col="Transaction Description",
                           synthetic_col="synthetic", fuzzy_min=80):
    """Series (index = df.index): origin date for synthetic rows, the row's own date for real rows."""
    dates = pd.to_datetime(df[date_col])
    if synthetic_col not in df.columns:
        return dates.copy()
    syn = df[synthetic_col].astype(bool).to_numpy()
    clean = df[desc_col].map(_clean)
    first_real = pd.Series(dates[~syn].values, index=clean[~syn].values).groupby(level=0).min()
    choices = list(first_real.index)
    origin = {}
    for s in pd.unique(clean[syn]):
        if s in first_real.index:
            origin[s] = first_real[s]
        elif choices:
            m = process.extractOne(s, choices, scorer=fuzz.ratio)
            origin[s] = first_real[choices[m[2]]] if m and m[1] >= fuzzy_min else EARLIEST
        else:
            origin[s] = EARLIEST
    out = dates.astype("datetime64[ns]").copy()
    out[syn] = pd.to_datetime(clean[syn].map(origin)).astype("datetime64[ns]").values
    return out


def usable(df, cutoff, origin):
    """Rows of df that may be used for a fit whose information cutoff is `cutoff`."""
    return df[origin.loc[df.index] < pd.Timestamp(cutoff)]
