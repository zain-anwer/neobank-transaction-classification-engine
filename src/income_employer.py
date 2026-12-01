"""Income + employer detection (Team 2, step 7). Deterministic rules; no model is trained.

IN : stream_id, is_recurring, regularity, frequency (recurrence module); counterparty / canonical_merchant,
     is_person_transfer (merchant module); prob_paycheck (category module); Transaction Type, Transaction Date,
     Debit/Credit Amount.
OUT: is_salary, employer, employer_confidence, income_stability, employer_change_flag, income_gap_flag
     (+ diagnostics: salary_score and its five components, days_since_salary).

Scoring (per credit row, causal: only the stream's rows in the trailing LOOKBACK_DAYS up to this row)
---------------------------------------------------------------------------------------------------
The stream's "salary band" = rows with amount >= BAND_LO x (median of the window's upper-half amounts). Small credits
from the same payer (expense refunds) fall outside the band and are never salary. On the band rows:
  months     share of the last N calendar months (N = months since the stream started, capped at MONTHS_WINDOW)
             that contain a band payment
  regularity share of the last REG_GAPS gaps between band payments within tolerance of a weekly / fortnightly /
             monthly period (computed here on band rows, so refunds from the same payer do not break it)
  amount     1 - min(MAD/median of band amounts / AMOUNT_CV_SCALE, 1)
  proba      mean category-model P(paycheck) of the band rows
  type       mean type signal of the band rows (BGC = 1.0, FPI = 0.5, others 0)
salary_score = weighted sum (weights in config, sum to 1). is_salary = credit & in band & score >= SALARY_T
(& not a person-to-person transfer, if EXCLUDE_PERSON_TRANSFERS).
employer_confidence = salary_score mapped through a frozen monotone calibration table (fitted on validation).
"""
import json
import numpy as np
import pandas as pd

DATE, TYPE, DEBIT, CREDIT = "Transaction Date", "Transaction Type", "Debit Amount", "Credit Amount"
OUTPUT_COLUMNS = ["is_salary", "employer", "employer_confidence", "income_stability", "employer_change_flag",
                  "income_gap_flag", "salary_score", "score_months", "score_regularity", "score_amount",
                  "score_proba", "score_type", "days_since_salary"]

DEFAULT_CONFIG = dict(
    WEIGHTS=dict(months=0.20, regularity=0.20, amount=0.15, proba=0.25, type=0.20),
    TYPE_SIGNAL={"BGC": 1.0, "FPI": 0.5},
    SALARY_FREQS=["weekly", "fortnightly", "monthly"],
    LOOKBACK_DAYS=190, MONTHS_WINDOW=6, BAND_LO=0.5, AMOUNT_CV_SCALE=0.25,
    SALARY_T=0.6, MIN_AMOUNT=50.0, EXCLUDE_PERSON_TRANSFERS=True,
    STABILITY_MONTHS=6, CHANGE_LOOKBACK_DAYS=120,
    PERIOD_DAYS={"weekly": 7, "fortnightly": 14, "monthly": 30.4}, PERIOD_TOL={"weekly": 2, "fortnightly": 3, "monthly": 5},
    REG_GAPS=6, GAP_FACTOR=1.5, GAP_TOL_DAYS=5, GAP_MAX_DAYS=183,   # beyond ~6 months income is treated as ended, not "in a gap"
    CALIBRATION=None,      # {"x": [...], "y": [...]} monotone map salary_score -> P(salary); None = identity
)


class IncomeEmployerDetector:
    def __init__(self, **config):
        cfg = json.loads(json.dumps(DEFAULT_CONFIG))
        cfg.update(config)
        self.cfg = cfg

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _amount(df):
        return (pd.to_numeric(df[DEBIT], errors="coerce").fillna(0).abs() + pd.to_numeric(df[CREDIT], errors="coerce").fillna(0).abs())

    def calibrate(self, score):
        c = self.cfg.get("CALIBRATION")
        s = np.asarray(score, float)
        if not c:
            return np.clip(s, 0, 1)
        return np.interp(s, c["x"], c["y"])

    def _check(self, df):
        need = [DATE, TYPE, DEBIT, CREDIT, "stream_id"]
        miss = [c for c in need if c not in df.columns]
        if miss:
            raise ValueError(f"Missing required columns: {miss} (run merchant + recurrence modules first)")

    # ------------------------------------------------------------------ stream scoring
    def _score_stream(self, g):
        """g: one credit stream, sorted by date. Returns DataFrame of components for each row (causal)."""
        cfg, w = self.cfg, self.cfg["WEIGHTS"]
        dates = g["_date"].to_numpy("datetime64[D]")
        amt = g["_amt"].to_numpy(float)
        proba = g["_proba"].to_numpy(float)
        tsig = g["_tsig"].to_numpy(float)
        reg = g["_reg"].to_numpy(float)
        months = (dates.astype("datetime64[M]").astype(int))
        n = len(g)
        out = np.zeros((n, 8))           # in_band, months, regularity, amount, proba, type, score, period
        lo = 0
        for k in range(n):
            while (dates[k] - dates[lo]).astype(int) > cfg["LOOKBACK_DAYS"]:
                lo += 1
            a = amt[lo:k + 1]
            upper = a[a >= np.median(a)]
            core = np.median(upper)
            band = a >= cfg["BAND_LO"] * core
            in_band = bool(band[-1]) and amt[k] >= cfg["MIN_AMOUNT"]
            idx = np.arange(lo, k + 1)[band]
            span = min(months[k] - months[0] + 1, cfg["MONTHS_WINDOW"])
            m_present = len(set(months[idx][months[idx] > months[k] - span]))
            c_months = m_present / span
            # band regularity once 2 band payments exist (one gap); before that, half of the recurrence module's regularity
            c_reg = self._band_regularity(dates[idx]) if len(idx) >= 2 else 0.5 * reg[k]
            if len(idx) >= 2:
                mg = np.median(np.diff(dates[idx]).astype(int))
                period = min(cfg["PERIOD_DAYS"].values(), key=lambda p_: abs(p_ - mg))
            else:
                period = cfg["PERIOD_DAYS"]["monthly"]
            ab = amt[idx]
            med = np.median(ab)
            if len(ab) >= 2 and med > 0:
                rcv = np.median(np.abs(ab - med)) / med
                c_amt = 1 - min(rcv / cfg["AMOUNT_CV_SCALE"], 1.0)
            else:
                c_amt = 0.5                                    # unknown with a single payment
            c_proba = float(np.mean(proba[idx]))
            c_type = float(np.mean(tsig[idx]))
            score = (w["months"] * c_months + w["regularity"] * c_reg + w["amount"] * c_amt
                     + w["proba"] * c_proba + w["type"] * c_type)
            out[k] = [in_band, c_months, c_reg, c_amt, c_proba, c_type, score, period]
        return pd.DataFrame(out, index=g.index, columns=["_in_band", "score_months", "score_regularity", "score_amount",
                                                         "score_proba", "score_type", "salary_score", "_period"])

    def _band_regularity(self, d):
        """Share of gaps between salary-band payments that sit within tolerance of the salary period implied by
        their median gap (weekly / fortnightly / monthly). Computed on band rows only, so refunds or one-off
        credits from the same payer do not break the rhythm of the salary itself."""
        gaps = np.diff(d).astype(int)
        gaps = gaps[-self.cfg["REG_GAPS"]:]
        med = np.median(gaps)
        best = None
        for name in self.cfg["SALARY_FREQS"]:
            per, tol = self.cfg["PERIOD_DAYS"][name], self.cfg["PERIOD_TOL"][name]
            if abs(med - per) <= tol and (best is None or abs(med - per) < abs(med - best[0])):
                best = (per, tol)
        if best is None:
            return 0.0
        return float(np.mean(np.abs(gaps - best[0]) <= best[1]))

    # ------------------------------------------------------------------ public API
    def transform(self, df):
        """Return df with the income/employer columns added (any input order; row order is preserved)."""
        self._check(df)
        cfg = self.cfg
        f = pd.DataFrame(index=df.index)
        f["_date"] = pd.to_datetime(df[DATE]).dt.normalize()
        f["_amt"] = self._amount(df)
        f["_credit"] = pd.to_numeric(df[CREDIT], errors="coerce").fillna(0) > 0
        f["_proba"] = pd.to_numeric(df["prob_paycheck"], errors="coerce").fillna(0.0) if "prob_paycheck" in df else 0.0
        f["_tsig"] = df[TYPE].astype(str).str.upper().str.strip().map(cfg["TYPE_SIGNAL"]).fillna(0.0)
        freq = df["frequency"].astype(str) if "frequency" in df else pd.Series("none", index=df.index)
        reg = pd.to_numeric(df["regularity"], errors="coerce").fillna(0.0) if "regularity" in df else pd.Series(0.0, index=df.index)
        rec = df["is_recurring"].astype(bool) if "is_recurring" in df else pd.Series(False, index=df.index)
        f["_reg"] = np.where(freq.isin(cfg["SALARY_FREQS"]) & rec, reg, 0.0)
        f["_stream"] = df["stream_id"].astype(str)
        f["_payer"] = (df["counterparty"] if "counterparty" in df else df.get("canonical_merchant", df["stream_id"])).astype(str)
        f["_p2p"] = df["is_person_transfer"].astype(int).astype(bool) if "is_person_transfer" in df else False
        f["_pos"] = np.arange(len(f))
        f = f.sort_values(["_date", "_pos"], kind="stable")

        comps = pd.DataFrame(0.0, index=f.index, columns=["_in_band", "score_months", "score_regularity", "score_amount",
                                                           "score_proba", "score_type", "salary_score", "_period"])
        cr = f[f["_credit"]]
        for _, g in cr.groupby("_stream", sort=False):
            comps.loc[g.index] = self._score_stream(g)
        f = f.join(comps)
        f["is_salary"] = f["_credit"] & (f["_in_band"] > 0) & (f["salary_score"] >= cfg["SALARY_T"])
        if cfg["EXCLUDE_PERSON_TRANSFERS"]:
            f["is_salary"] &= ~f["_p2p"].astype(bool)
        f["employer"] = np.where(f["is_salary"], f["_payer"], "")
        f["employer_confidence"] = np.where(f["_credit"], self.calibrate(f["salary_score"]), 0.0)

        # ---- customer-level, causal state (walk rows in date order) ----
        dates = f["_date"].to_numpy("datetime64[D]")
        sal = f["is_salary"].to_numpy(); emp = f["employer"].to_numpy(); amt = f["_amt"].to_numpy()
        per_s = f["_period"].to_numpy()
        stab = np.zeros(len(f)); change = np.zeros(len(f), bool); gap = np.zeros(len(f), bool)
        dss = np.full(len(f), np.nan)
        last_sal_date, last_period = None, None
        seen_emp = {}                     # employer -> first salary date
        last_by_emp = {}                  # employer -> last salary date
        hist_d, hist_a = [], []           # salary history (dates, amounts)
        for i in range(len(f)):
            d = dates[i]
            if sal[i]:
                prev_gap_ref = last_sal_date
                if emp[i] not in seen_emp:
                    recent_other = any((d - ld).astype(int) <= cfg["CHANGE_LOOKBACK_DAYS"]
                                       for e, ld in last_by_emp.items() if e != emp[i])
                    change[i] = recent_other
                    seen_emp[emp[i]] = d
                if prev_gap_ref is not None:
                    lim = cfg["GAP_FACTOR"] * last_period + cfg["GAP_TOL_DAYS"]
                    gap[i] = (d - prev_gap_ref).astype(int) > lim
                last_sal_date, last_by_emp[emp[i]] = d, d
                last_period = per_s[i]
                hist_d.append(d); hist_a.append(amt[i])
            elif last_sal_date is not None:
                lim = cfg["GAP_FACTOR"] * last_period + cfg["GAP_TOL_DAYS"]
                since = (d - last_sal_date).astype(int)
                gap[i] = lim < since <= cfg["GAP_MAX_DAYS"]
            if last_sal_date is not None:
                dss[i] = (d - last_sal_date).astype(int)
                stab[i] = self._stability(np.array(hist_d), np.array(hist_a), d)
        f["income_stability"], f["employer_change_flag"], f["income_gap_flag"], f["days_since_salary"] = stab, change, gap, dss

        f = f.sort_values("_pos")
        out = df.drop(columns=[c for c in OUTPUT_COLUMNS if c in df.columns]).copy()
        for c in OUTPUT_COLUMNS:
            out[c] = f[c].to_numpy()
        out["employer_confidence"] = out["employer_confidence"].astype(float).round(4)
        out["income_stability"] = out["income_stability"].astype(float).round(4)
        return out

    def _stability(self, hd, ha, d):
        """Share of the last STABILITY_MONTHS complete calendar months with salary x (1 - CV of monthly totals),
        counting only months since the first salary."""
        M = self.cfg["STABILITY_MONTHS"]
        cur = d.astype("datetime64[M]")
        first = hd.min().astype("datetime64[M]")
        months = [cur - k for k in range(1, M + 1) if cur - k >= first]
        if not months:
            return 0.0
        hm = hd.astype("datetime64[M]")
        totals = np.array([ha[hm == m].sum() for m in months])
        present = (totals > 0).mean()
        nz = totals[totals > 0]
        cv = nz.std() / nz.mean() if len(nz) >= 2 and nz.mean() > 0 else 0.0
        return float(present * (1 - min(cv, 1.0)))

    # ------------------------------------------------------------------ persistence
    def config(self):
        return self.cfg

    def save(self, path):
        json.dump(self.cfg, open(path, "w"), indent=2)

    @classmethod
    def load(cls, path):
        cfg = json.load(open(path))
        return cls(**{k: v for k, v in cfg.items() if k in DEFAULT_CONFIG})
