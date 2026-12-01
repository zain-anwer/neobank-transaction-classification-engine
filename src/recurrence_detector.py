"""Recurrence detection module (Team 2, step 2). Statistical rules, not a trained model.

DataFrame (with merchant columns) in -> same DataFrame out with recurrence columns added.
Uses no Category label. Causal: every row sees only its own stream's past and itself.

Stream = counterparty (from the merchant module; falls back to canonical_merchant, then to the cleaned description)
         + direction (debit / credit).

Output columns
--------------
stream_id               "<counterparty>|<direction>"
n_occ                   transactions in the stream up to and including this row
regularity              share of the last WINDOW gaps that fall within tolerance of the candidate period (0-1)
interval_cv, amount_cv  coefficient of variation of the last gaps / amounts
days_since_prev         days since the previous transaction of the same stream (NaN for the first)
is_recurring            bool
frequency               weekly | fortnightly | monthly | quarterly | yearly | none
recurrence_type         fixed_<frequency> | variable_<frequency> | none
recurrence_confidence   routing score 0-1 (not a classifier feature)
next_expected_date      date + period, for recurring rows (NaT otherwise)
"""
import re
import json
import numpy as np
import pandas as pd

DATE, DESC, TYPE, DEBIT, CREDIT = "Transaction Date", "Transaction Description", "Transaction Type", "Debit Amount", "Credit Amount"
REQUIRED_COLUMNS = [DATE, DESC, DEBIT, CREDIT]
OUTPUT_COLUMNS = ["stream_id", "n_occ", "regularity", "interval_cv", "amount_cv", "days_since_prev", "is_recurring",
                  "frequency", "recurrence_type", "recurrence_confidence", "next_expected_date"]

DEFAULT_CONFIG = dict(
    BASE_TOL={"weekly": [7, 2], "fortnightly": [14, 3], "monthly": [30.4, 5],
              "quarterly": [91, 8], "yearly": [365, 10]},       # (period in days, tolerance in days)
    TOL_SCALE=1.0, MIN_REG=0.7, MIN_OCC=3, WINDOW=6, FIXED_CV=0.05,
    HIGH_FREQ=["weekly", "fortnightly"], HF_MAX_AMOUNT_CV=None,  # amount gate for weekly/fortnightly (None = off)
    CONF_WEIGHTS=[0.5, 0.3, 0.2],                              # regularity, history length, amount stability
    PROXY_TYPES=["SO", "DD", "D/D"],                           # bank codes that are recurring by definition (evaluation only)
)


def clean_desc(text):
    text = str(text).lower()
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text if text else "unknown_desc"


def stream_keys(df):
    """Stream id per row: counterparty|direction. Unresolved names fall back to the cleaned description."""
    credit = pd.to_numeric(df[CREDIT], errors="coerce").fillna(0.0)
    direction = np.where(credit > 0, "credit", "debit")
    fallback = df[DESC].map(clean_desc)
    if "counterparty" in df.columns:
        key = df["counterparty"]
    elif "canonical_merchant" in df.columns:
        key = df["canonical_merchant"]
    else:
        key = pd.Series(np.nan, index=df.index)
    key = key.astype("object").where(key.notna(), None)
    bad = key.isna() | key.astype(str).isin(["", "unknown", "other", "nan"])
    key = key.where(~bad, fallback).astype(str)
    return key + "|" + pd.Series(direction, index=df.index)


class RecurrenceDetector:
    def __init__(self, **config):
        cfg = json.loads(json.dumps(DEFAULT_CONFIG))
        cfg.update(config)
        self.cfg = cfg

    # ------------------------------------------------------------------ rules
    def match_period(self, median_gap, tol_scale):
        best = None
        for name, (period, tol) in self.cfg["BASE_TOL"].items():
            gap = abs(median_gap - period)
            if gap <= tol * tol_scale and (best is None or gap < best[3]):
                best = (name, period, tol * tol_scale, gap)
        return best

    def _score_stream(self, dates, amts, tol_scale):
        """Causal statistics for every row of ONE stream (dates sorted ascending)."""
        n_all = len(dates)
        W, MIN_OCC = self.cfg["WINDOW"], self.cfg["MIN_OCC"]
        gaps_all = np.diff(dates).astype("timedelta64[D]").astype(float)
        out = np.full((n_all, 5), np.nan)            # regularity, interval_cv, amount_cv, period, days_since_prev
        freq = np.array(["none"] * n_all, dtype=object)
        out[1:, 4] = gaps_all
        out[:, 0] = 0.0
        for k in range(n_all):
            n = k + 1
            if n < MIN_OCC:
                continue
            lo = max(0, n - (W + 1))
            g = gaps_all[lo:k]
            a = amts[lo:n]
            m = self.match_period(np.median(g), tol_scale)
            if m is None:
                continue
            name, period, tol, _ = m
            freq[k] = name
            out[k, 0] = float(np.mean(np.abs(g - period) <= tol))
            out[k, 1] = g.std() / g.mean() if g.mean() > 0 else np.nan
            out[k, 2] = a.std() / a.mean() if a.mean() > 0 else np.nan
            out[k, 3] = period
        return out, freq

    def compute_features(self, df, tol_scale=None):
        """Raw causal statistics for every row (index aligned with df)."""
        tol_scale = self.cfg["TOL_SCALE"] if tol_scale is None else tol_scale
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        f = pd.DataFrame(index=df.index)
        f["stream_id"] = stream_keys(df)
        f["_date"] = pd.to_datetime(df[DATE]).values.astype("datetime64[D]")
        f["_amt"] = (pd.to_numeric(df[DEBIT], errors="coerce").fillna(0.0).abs()
                     + pd.to_numeric(df[CREDIT], errors="coerce").fillna(0.0).abs()).values
        f["_pos"] = np.arange(len(f))
        f = f.sort_values(["_date", "_pos"], kind="stable")
        res = np.full((len(f), 5), np.nan); freq = np.array(["none"] * len(f), dtype=object); nocc = np.zeros(len(f), int)
        loc = {p: i for i, p in enumerate(f["_pos"].to_numpy())}
        for _, g in f.groupby("stream_id", sort=False):
            o, fr = self._score_stream(g["_date"].to_numpy(), g["_amt"].to_numpy(), tol_scale)
            idx = [loc[p] for p in g["_pos"].to_numpy()]
            res[idx], freq[idx], nocc[idx] = o, fr, np.arange(1, len(g) + 1)
        f[["regularity", "interval_cv", "amount_cv", "_period", "days_since_prev"]] = res
        f["frequency"], f["n_occ"] = freq, nocc
        f["regularity"] = f["regularity"].fillna(0.0)
        return f.sort_values("_pos").drop(columns=["_pos", "_amt"])

    def decide(self, feats, min_reg=None, hf_max_cv="config"):
        """High-frequency gate: a weekly/fortnightly stream counts as recurring only if its amounts are stable
        (amount_cv <= HF_MAX_AMOUNT_CV). Weekly grocery shopping is a habit, a weekly cleaner is a commitment."""
        min_reg = self.cfg["MIN_REG"] if min_reg is None else min_reg
        hf_max_cv = self.cfg["HF_MAX_AMOUNT_CV"] if hf_max_cv == "config" else hf_max_cv
        out = feats.copy()
        out["is_recurring"] = (out.frequency != "none") & (out.regularity >= min_reg) & (out.n_occ >= self.cfg["MIN_OCC"])
        if hf_max_cv is not None:
            hf = out.frequency.isin(self.cfg["HIGH_FREQ"])
            out["is_recurring"] &= ~hf | (out.amount_cv.fillna(np.inf) <= hf_max_cv)
        amt_type = np.where(out.amount_cv <= self.cfg["FIXED_CV"], "fixed", "variable")
        out["recurrence_type"] = np.where(out.is_recurring, amt_type + "_" + out.frequency.astype(str), "none")
        out["frequency"] = np.where(out.is_recurring, out.frequency, "none")
        w = self.cfg["CONF_WEIGHTS"]
        stability = 1 - np.minimum(out.amount_cv.fillna(1.0), 1.0)
        conf = w[0] * out.regularity + w[1] * np.minimum(out.n_occ / self.cfg["WINDOW"], 1.0) + w[2] * stability
        out["recurrence_confidence"] = np.where(out.is_recurring, conf.round(3), 0.0)
        nxt = pd.to_datetime(out["_date"]) + pd.to_timedelta(out["_period"].round(), unit="D")
        out["next_expected_date"] = nxt.where(out.is_recurring)
        return out

    def transform(self, df, history=None):
        """Return df with recurrence columns. `history` (earlier rows of the same customer, same columns) is used as
        stream context only and is not returned."""
        if history is not None and len(history):
            h = history.copy(); h["_is_hist"] = True
            d = df.copy(); d["_is_hist"] = False
            both = pd.concat([h, d], ignore_index=True)
            feats = self.decide(self.compute_features(both))
            feats = feats[~both["_is_hist"].to_numpy()]
            feats.index = df.index
        else:
            feats = self.decide(self.compute_features(df))
        base = df.drop(columns=[c for c in OUTPUT_COLUMNS if c in df.columns])
        return pd.concat([base, feats[OUTPUT_COLUMNS]], axis=1)

    # ------------------------------------------------------------------ persistence
    def config(self):
        return self.cfg

    def save(self, path):
        json.dump(self.cfg, open(path, "w"), indent=2)

    @classmethod
    def load(cls, path):
        cfg = json.load(open(path))
        cfg = {k: v for k, v in cfg.items() if k in DEFAULT_CONFIG}
        return cls(**cfg)
