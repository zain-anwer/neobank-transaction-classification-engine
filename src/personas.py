"""Synthetic personas for evaluating income + employer detection (evaluation only).

Each persona is a small, raw transaction frame (the 5 required columns) plus ground-truth columns:
  truth_salary (bool), truth_employer (str), truth_change (bool: first salary from a new employer while another was
  recent), truth_gap (bool: salary resumes after a gap / row falls inside a gap).
Background spending (groceries, bills, savings round-ups, interest) is added to every persona so detection works
inside realistic noise. Fully seeded and deterministic.
"""
import numpy as np
import pandas as pd

START = pd.Timestamp("2023-01-01")


def _last_working_day(y, m):
    d = pd.Timestamp(year=y, month=m, day=1) + pd.offsets.MonthEnd(0)
    while d.weekday() >= 5:
        d -= pd.Timedelta(days=1)
    return d


def _row(date, typ, desc, debit=0.0, credit=0.0, **truth):
    r = {"Transaction Date": pd.Timestamp(date), "Transaction Type": typ, "Transaction Description": desc,
         "Debit Amount": round(float(debit), 2), "Credit Amount": round(float(credit), 2),
         "truth_salary": False, "truth_employer": "", "truth_change": False, "truth_gap": False}
    r.update(truth)
    return r


def _background(rng, months):
    rows = []
    end = START + pd.DateOffset(months=months)
    d = START
    while d < end:
        if rng.random() < 0.5:
            rows.append(_row(d, "DEB", rng.choice(["tesco stores 2231", "lidl gb nottingham", "sainsburys s/mkts"]), debit=rng.uniform(8, 70)))
        if rng.random() < 0.3:
            rows.append(_row(d, "BP", "save the change", debit=rng.uniform(0.1, 1.0)))
        if rng.random() < 0.15:
            rows.append(_row(d, "DEB", rng.choice(["starbucks", "greggs plc", "deliveroo"]), debit=rng.uniform(3, 25)))
        d += pd.Timedelta(days=1)
    for k in range(months):
        m0 = START + pd.DateOffset(months=k)
        rows.append(_row(m0 + pd.Timedelta(days=2), "DD", "virgin media pymts", debit=45.0))
        rows.append(_row(m0 + pd.Timedelta(days=4), "DD", "severn trent water", debit=31.5))
        rows.append(_row(m0, "INT", "interest (gross)", credit=rng.uniform(0.5, 4.0)))
    return rows


def _monthly_salary(rng, months, employer_desc, employer_key, base, ttype="BGC", skip=(), start_k=0, change_at=None):
    rows = []
    last_paid = None
    for k in range(start_k, months):
        m = START + pd.DateOffset(months=k)
        if k in skip:
            continue
        d = _last_working_day(m.year, m.month)
        gap = last_paid is not None and (k - last_paid) > 1
        rows.append(_row(d, ttype, employer_desc, credit=base * rng.uniform(0.99, 1.01), truth_salary=True,
                         truth_employer=employer_key, truth_change=(change_at == k), truth_gap=gap))
        last_paid = k
    return rows


def make_personas(seed=7, months=18):
    rng = np.random.default_rng(seed)
    P = {}

    P["stable_monthly"] = _monthly_salary(rng, months, "acme logistics ltd", "acme logistics", 2400)

    P["employer_change"] = (_monthly_salary(rng, 9, "northwind traders", "northwind traders", 2100)
                            + _monthly_salary(rng, months, "contoso ltd salary", "contoso salary", 2650, start_k=9, change_at=9))

    P["income_gap"] = _monthly_salary(rng, months, "fabrikam inc", "fabrikam inc", 2300, skip=(7, 8, 9))

    weekly = []
    d = START + pd.Timedelta(days=4)
    while d < START + pd.DateOffset(months=months):
        weekly.append(_row(d, "FPI", "quickstaff agency", credit=rng.uniform(440, 460), truth_salary=True, truth_employer="quickstaff agency"))
        d += pd.Timedelta(days=7)
    P["weekly_agency_pay"] = weekly

    fam = []
    for k in range(months):
        fam.append(_row(START + pd.DateOffset(months=k), "FPI", "j smith", credit=500.0))
    P["family_support_no_salary"] = fam + [_row(START + pd.Timedelta(days=40), "FPO", "j smith", debit=60)]

    gig = []
    d = START
    while d < START + pd.DateOffset(months=months):
        d += pd.Timedelta(days=int(rng.integers(2, 12)))
        gig.append(_row(d, "FPI", "uber bv payout", credit=rng.uniform(40, 380)))
    P["gig_irregular_no_salary"] = gig

    sal = _monthly_salary(rng, months, "globex corp", "globex corp", 3100)
    refunds = [_row(START + pd.DateOffset(months=k) + pd.Timedelta(days=12), "BGC", "globex corp", credit=rng.uniform(20, 140))
               for k in range(0, months, 2)]
    P["salary_plus_expense_refunds"] = sal + refunds

    P["second_job"] = (_monthly_salary(rng, months, "initech payroll", "initech payroll", 2200)
                       + _monthly_salary(rng, months, "hooli ltd", "hooli", 900, start_k=6, change_at=6))

    out = {}
    for name, rows in P.items():
        df = pd.DataFrame(rows + _background(rng, months)).sort_values("Transaction Date", kind="stable").reset_index(drop=True)
        df.insert(0, "Transaction Number", np.arange(len(df)))
        # truth_gap on non-salary rows: inside a gap if > 46 days since the last true salary and a salary existed
        last = None
        tg = df["truth_gap"].to_numpy().copy()
        for i, r in df.iterrows():
            if r.truth_salary:
                last = r["Transaction Date"]
            elif last is not None and (r["Transaction Date"] - last).days > 50:
                tg[i] = True
        df["truth_gap"] = tg
        df["persona"] = name
        out[name] = df
    return out
