"""End-to-end enrichment pipeline (Team 2: Transaction Classification Engine).

    raw transactions --> [1] merchant resolution --> [2] recurrence detection --+
           |                                                                   +--> [7] income + employer --> enriched
           +----------> [3] category classification (raw columns only) -------+

Usage (Python):
    from enrich_pipeline import EnrichmentPipeline
    pipe = EnrichmentPipeline("artefacts")              # deployment artefacts (fitted on all rows)
    enriched = pipe.run(df)                             # any number of rows, any order; row order is preserved

Usage (CLI):
    python src/enrich_pipeline.py input.csv output.csv [--artefacts artefacts] [--variant deploy|eval]

`variant="eval"` loads the artefacts fitted on pre-test rows only (for honest held-out evaluation).
Required input columns: Transaction Date, Transaction Type, Transaction Description, Debit Amount, Credit Amount.
"""
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from merchant_resolver import MerchantResolver, OUTPUT_COLUMNS as MERCHANT_COLS          # noqa: E402
from recurrence_detector import RecurrenceDetector, OUTPUT_COLUMNS as RECURRENCE_COLS    # noqa: E402
from category_classifier import TransactionCategoryClassifier                            # noqa: E402
from income_employer import IncomeEmployerDetector, OUTPUT_COLUMNS as INCOME_COLS        # noqa: E402

REQUIRED_COLUMNS = ["Transaction Date", "Transaction Type", "Transaction Description", "Debit Amount", "Credit Amount"]


class EnrichmentPipeline:
    def __init__(self, artefact_dir="artefacts", variant="deploy"):
        suffix = "_eval" if variant == "eval" else ""
        p = lambda name: os.path.join(artefact_dir, name)
        self.variant = variant
        self.merchant = MerchantResolver.load(p(f"merchant_resolver{suffix}.joblib"))
        self.recurrence = RecurrenceDetector.load(p("recurrence_config.json"))
        self.category = TransactionCategoryClassifier.load(p(f"category_model{suffix}.joblib"))
        inc = p("income_config.json")
        self.income = IncomeEmployerDetector.load(inc) if os.path.exists(inc) else IncomeEmployerDetector()

    @staticmethod
    def _check(df):
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    def run(self, df, history=None, explain=True, steps=("merchant", "recurrence", "category", "income")):
        """Enrich `df`. `history` = earlier transactions of the same customer (same columns): used as context for the
        causal recurrence/income statistics and category context features, not returned."""
        self._check(df)
        if len(df) == 0:
            return df.copy()
        cur = df.copy()
        cur["__row"] = np.arange(len(cur))
        if history is not None and len(history):
            self._check(history)
            h = history.copy(); h["__row"] = -1
            work = pd.concat([h, cur], ignore_index=True)
        else:
            work = cur.reset_index(drop=True)
        work["Transaction Date"] = pd.to_datetime(work["Transaction Date"])
        for c in ("Debit Amount", "Credit Amount"):
            work[c] = pd.to_numeric(work[c], errors="coerce").fillna(0.0)
        # canonical order: date, then a deterministic tie-break, so results never depend on the input row order
        # (bank exports have dates only, so same-day transactions need a fixed order)
        tie = ["Transaction Number"] if "Transaction Number" in work.columns else []
        tie += ["Transaction Description", "Transaction Type", "Debit Amount", "Credit Amount"]
        work = work.sort_values(["Transaction Date"] + tie, kind="stable").reset_index(drop=True)

        out = work
        if "merchant" in steps:
            out = self.merchant.transform(out)                      # [1] merchant details
        if "recurrence" in steps:
            out = self.recurrence.transform(out)                    # [2] recurrence on the merchant-enriched frame
        if "category" in steps:                                     # [3] category on the ORIGINAL columns only
            raw = work[REQUIRED_COLUMNS]
            cat = self.category.predict_df(raw, explain=explain)
            out = pd.concat([out.drop(columns=[c for c in cat.columns if c in out.columns]), cat], axis=1)
        if "income" in steps and "stream_id" in out.columns:
            if "prob_paycheck" not in out.columns:
                out["prob_paycheck"] = 0.0
            out = self.income.transform(out)                        # [7] income + employer

        out = out[out["__row"] >= 0].sort_values("__row")
        out.index = df.index
        return out.drop(columns="__row")

    def describe(self):
        return dict(variant=self.variant, merchant=self.merchant.config(), recurrence=self.recurrence.config(),
                    category=self.category.config(), income=self.income.config(),
                    added_columns=dict(merchant=MERCHANT_COLS, recurrence=RECURRENCE_COLS,
                                       category=["predicted_category", "category_confidence", "top2_category", "top2_proba",
                                                 "top3_category", "top3_proba", "margin", "entropy", "confidence_band",
                                                 "route", "reason_code", "text_known", "explanation", "prob_<class>"],
                                       income=INCOME_COLS))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Enrich a transactions CSV with merchant, recurrence, category and income columns.")
    ap.add_argument("input"); ap.add_argument("output")
    ap.add_argument("--artefacts", default=os.path.join(os.path.dirname(HERE), "artefacts"))
    ap.add_argument("--variant", default="deploy", choices=["deploy", "eval"])
    ap.add_argument("--no-explain", action="store_true")
    a = ap.parse_args(argv)
    df = pd.read_csv(a.input)
    pipe = EnrichmentPipeline(a.artefacts, a.variant)
    out = pipe.run(df, explain=not a.no_explain)
    out.to_csv(a.output, index=False)
    print(f"enriched {len(out)} rows -> {a.output} ({out.shape[1] - df.shape[1]} columns added)")


if __name__ == "__main__":
    main()
