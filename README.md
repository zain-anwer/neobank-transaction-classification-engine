# Team 2: Transaction Classification Engine (MoneyVis, augmented)

Merchant resolution, then recurrence detection, then category classification, then income and employer detection. Every module is **DataFrame in, same DataFrame out with columns added**. All of it runs offline. The modules work on any number of rows and in any row order.

## Quick start

```bash
pip install -r requirements.txt
# enrich any CSV that has the 5 raw columns
python src/enrich_pipeline.py my_transactions.csv enriched.csv            # deployment artefacts
python src/enrich_pipeline.py my_transactions.csv enriched.csv --variant eval   # pre-test artefacts (honest evaluation)
```

```python
import sys; sys.path.insert(0, "src")
from enrich_pipeline import EnrichmentPipeline
pipe = EnrichmentPipeline("artefacts")          # loads all 4 frozen modules
out = pipe.run(df)                              # df: Transaction Date, Transaction Type, Transaction Description, Debit Amount, Credit Amount
out = pipe.run(new_rows, history=earlier_rows)  # incremental scoring with the customer's history as context
```

You can re-run everything with `bash run_all.sh`, which executes notebooks 03 to 06 in order. The whole run takes about 3 minutes on a CPU.

## What is in the folder

| Path | What it is |
|---|---|
| `notebooks/03_merchant_resolution.ipynb` | Builds, tunes and evaluates the merchant resolver. Writes `src/merchant_resolver.py`. |
| `notebooks/04_recurrence_detection.ipynb` | Tunes and evaluates the recurrence rules. Writes `src/recurrence_detector.py`. |
| `notebooks/05_category_classification.ipynb` | Trains and evaluates the category model. Writes `src/category_classifier.py`. |
| `notebooks/06_income_employer_detection.ipynb` | Income and employer detection (step 7), the synthetic personas, the end-to-end pipeline and the contract checks. |
| `src/` | Standalone modules, plus `enrich_pipeline.py` (the loader) and `leakage.py` / `personas.py` (used for evaluation only). |
| `artefacts/` | Frozen settings and models (see below). |
| `outputs/moneyvis_fully_enriched.csv` | The full dataset passed through the deployment pipeline: 11,557 rows, 67 added columns. |
| `outputs/*_to_label.csv` | Templates for hand-labelling, with no predictions included (merchant gold set, recurrence streams). |

Each notebook carries its own module source in a `%%writefile` cell, so it also runs on its own in Colab. Upload the CSV next to it.

### Frozen artefacts

| Module | Deployment (fit on all rows) | Evaluated (fit on pre-test rows) | Settings |
|---|---|---|---|
| Merchant | `merchant_resolver.joblib` | `merchant_resolver_eval.joblib` | `merchant_config.json`: FUZZY_T=85 (token_sort_ratio), CLUSTER_DIST=0.3, ASSIGN_SIM=0.8, PURITY_MIN=0.9 |
| Recurrence | rules only | same | `recurrence_config.json`: TOL_SCALE=0.5, MIN_REG=0.5, HF_MAX_AMOUNT_CV=0.05, WINDOW=6, MIN_OCC=3 |
| Category | `category_model.joblib` | `category_model_eval.joblib` | `category_model_config.json`: LR + LightGBM blend (w=0.25), T=1, thresholds low 0.30 / high 0.47 |
| Income | rules only | same | `income_config.json`: weights, SALARY_T=0.55, calibration table |

## Columns added

* **Merchant:** `canonical_merchant`, `counterparty`, `match_confidence`, `resolution_method`, `merchant_category`, `merchant_category_purity`, `is_person_transfer`
* **Recurrence:** `stream_id`, `n_occ`, `regularity`, `interval_cv`, `amount_cv`, `days_since_prev`, `is_recurring`, `frequency`, `recurrence_type`, `recurrence_confidence`, `next_expected_date`
* **Category:** `predicted_category`, `category_confidence`, `top2/3_category`, `top2/3_proba`, `margin`, `entropy`, `confidence_band`, `route` (auto_accept / manual_review / unknown), `reason_code`, `text_known`, `explanation`, and `prob_<class>` for every class
* **Income:** `is_salary`, `employer`, `employer_confidence`, `income_stability`, `employer_change_flag`, `income_gap_flag`, plus the diagnostics `salary_score`, the five `score_*` components and `days_since_salary`

## Important finding: the augmented file leaks the future

The synthetic rows dated 2010 to 2015 copy and misspell real merchants. That includes merchants that first appear in the real data only in the test period (from Sep 2020). **714 of the 4,990 synthetic rows copy a test-period merchant.** A model trained on them has effectively seen the test set.

`src/leakage.py` gives every synthetic row an origin date: the first time its source description appears in the real data. Each fit only uses synthetic rows that existed before that fit's cutoff. Every held-out number below follows this rule. The contaminated numbers are shown only so you can see the size of the effect.

| Category model on test | Accuracy | Macro-F1 | Log-loss |
|---|---|---|---|
| Real rows only | 0.859 | 0.776 | 0.545 |
| **Leak-free augmentation (final)** | **0.864** | **0.739** | **0.481** |
| Contaminated (all synthetic rows) | 0.958 | 0.901 | 0.162 |

Once the leak is removed, the augmentation is roughly neutral. If a report quotes ~96% accuracy on this file, the number is inflated.

## Results (real held-out = last 20% of rows, 2020-09-01 to 2022-07-25, 2,331 rows, scored once)

Split: test = last 20% of rows and validation = the previous 15%. Boundaries snap to month starts, so the split adapts to any dataset length.

**1. Merchant resolution.** This dataset has no merchant gold labels, so precision is measured by a proxy: whether the merchant's training category matches the row's true category ("category consistency").
* Coverage 0.796. Category consistency 0.850 (an exact-string baseline gets 0.391 coverage). 37% of test rows have a description never seen in training.
* By layer, consistency is 0.929 for exact, 0.989 for alias and 1.000 for cluster matches. Unresolved rows go to `unknown`, which means review.
* Leave-one-merchant-out: an unseen merchant almost always falls to `unknown`, not to a wrong merchant.
* Noise robustness: at 20% noise, 84% of resolutions agree with the clean result and only 2.5% switch to a different merchant; the rest fall to `unknown`.

**2. Recurrence detection.**

| Label | Method | Precision | Recall | F1 |
|---|---|---|---|---|
| SO/DD proxy | Baseline: stream has ≥3 transactions | 0.081 | 0.977 | 0.150 |
| SO/DD proxy | Rules | 0.453 | 0.909 | 0.605 |
| Recurring-by-nature proxy | Rules | 0.652 | 0.920 | 0.763 |
| Stream level (132 streams) | Rules | 0.714 | 0.938 | 0.811 |

Most "false positives" against the proxy are genuine recurring payments that are not SO/DD: salary, interest, subscriptions.

**3. Category classification.**
* Accuracy 0.864, macro-F1 0.739, ECE 0.042.
* Routing: `auto_accept` covers 82% of rows at **96.8% accuracy**. `manual_review` covers 9% and `unknown` covers 9%.
* Paycheck: precision 0.917, recall 1.0.
* Across the rolling folds before the test period: accuracy 0.869 ± 0.061.

**7. Income and employer detection.**

| | Precision | Recall | F1 |
|---|---|---|---|
| Test, credit rows (183) | 1.000 | 1.000 | 1.000 |
| Test, streams (37) | 1.000 | 1.000 | 1.000 |
| Baseline: category model alone, rows | 0.917 | 1.000 | 0.957 |
| Synthetic personas, salary rows (8 personas) | 0.983 | 0.960 | 0.971 |

* Calibration on test: Brier 0.175 → 0.025 and ECE 0.356 → 0.058 after the frozen validation calibration.
* Personas: both employer-change events were detected with no false events. Family support (a monthly FPI or standing order from a person) is not counted as salary. Expense refunds from the employer are not counted either.
* The detector misses the first payment from a new employer, because a causal detector needs two payments.
* Irregular gig payouts produce 3 false salary rows at the frozen threshold. The threshold sensitivity table in notebook 04 shows the trade-off.
* The real test period contains a single, easy employer. The personas are the meaningful test.

## Improvements made (details in each notebook's "What changed" table)

* **All modules:** the split is now length-agnostic, no dates are hard-coded, and fitting is leak-free (`leakage.py`). Each module is a standalone script with frozen artefacts, and checks cover reload, single rows, empty frames and missing columns.
* **Merchant:**
  * New `counterparty` column. Previously every person was merged into a single `personal_transfer` stream.
  * The dictionary now runs before the person heuristic.
  * Standing orders (SO) and business words are handled by the person rule.
  * Aliases are pruned automatically instead of failing an `assert`.
  * The fuzzy scorer was changed: under the old `token_set_ratio`, the string `k` scored 100 against `t k maxx`.
  * Resolution runs once per unique string, so it is fast.
  * The duplicated ML fallback was removed.
* **Recurrence:**
  * Fixed the proxy bug. The data uses `DD`, but the code looked for `D/D`, so tuning had been done against standing orders only.
  * Streams are now keyed by counterparty.
  * An amount gate stops weekly or fortnightly shopping habits from counting as commitments.
  * New outputs: `regularity` and `next_expected_date`.
  * A `history=` argument allows incremental scoring.
* **Category:**
  * Folds are now relative to the data instead of hard-coded years.
  * New `explanation` column (top word/type/amount evidence) and `unfamiliar_description` reason code.
  * Ablations for the synthetic data.
  * Empty input is now handled.
* **Pipeline:** row order is canonicalised, so the result does not depend on input order. A history-consistent incremental mode was added.

## Still needs a human

* `outputs/merchant_gold_to_label.csv` (250 rows) and `outputs/recurrence_to_label.csv` (60 streams) need hand labels to replace the proxy metrics. Each notebook picks the labelled file up automatically (`data/merchant_gold_labelled.csv`, `data/recurrence_gold_labelled.csv`).
* Results cover one customer plus synthetic back-fill. They show the method works on this customer's later data, not that it generalises across customers.
