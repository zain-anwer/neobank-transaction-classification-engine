"""Transaction category classifier (Team 2, step 3): standalone, offline, DataFrame in -> DataFrame out.

Independent of merchant resolution and recurrence detection: it uses only the raw description text,
transaction type, amount/direction, calendar fields and (optionally) the customer's preceding transactions.
"""
import re
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib
from scipy import sparse
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

REQUIRED_COLUMNS = ["Transaction Date", "Transaction Type", "Transaction Description", "Debit Amount", "Credit Amount"]
RARE = "rare_other"


def clean_desc(text):
    """Project-wide preliminary cleaning (lowercase, drop digits and month abbreviations)."""
    text = str(text).lower()
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text if text else "unknown_desc"


def temporal_split(dates, test_frac=0.20, val_frac=0.15):
    """Length-agnostic temporal split aligned to month starts (same rule as the merchant module).
    Returns (val_start, test_start)."""
    d = pd.to_datetime(pd.Series(dates)).sort_values().reset_index(drop=True)
    if len(d) < 10:
        raise ValueError("need at least 10 rows to split")

    def boundary(sub, frac):
        q = sub.iloc[int(np.floor(len(sub) * (1 - frac)))]
        b = q.to_period("M").to_timestamp()
        if b <= sub.iloc[0] or (sub >= b).mean() > 2 * frac:
            b = q.normalize()
        return b

    test_start = boundary(d, test_frac)
    val_start = boundary(d[d < test_start], val_frac / (1 - test_frac))
    return val_start, test_start


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class TransactionCategoryClassifier:
    def __init__(self, k_lags=3, use_context=True, rare_min=10, word_features=1000, char_features=2000,
                 lgbm_params=None, max_estimators=400, early_stopping=30, target_accuracy=0.95,
                 review_accuracy=0.80, min_support=20, direction_constraint=False, seed=42):
        self.k_lags, self.use_context, self.rare_min = k_lags, use_context, rare_min
        self.word_features, self.char_features = word_features, char_features
        self.lgbm_params = dict(num_leaves=15, learning_rate=0.08, min_child_samples=8, colsample_bytree=0.5,
                                subsample=0.8, subsample_freq=1, reg_lambda=1.0)
        self.lgbm_params.update(lgbm_params or {})
        self.max_estimators, self.early_stopping = max_estimators, early_stopping
        self.target_accuracy, self.review_accuracy, self.min_support = target_accuracy, review_accuracy, min_support
        self.direction_constraint, self.seed = direction_constraint, seed
        self.classes_ = None

    # ------------------------------------------------------------------ input handling
    def _check(self, df):
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    def _frame(self, df, history=None):
        """Chronologically ordered frame (history first); `_pos` maps rows back to the caller's order."""
        self._check(df)
        parts = []
        if self.use_context and history is not None and len(history):
            self._check(history)
            h = history[REQUIRED_COLUMNS].copy(); h["_pos"] = -1; parts.append(h)
        d = df[REQUIRED_COLUMNS].copy(); d["_pos"] = np.arange(len(d)); parts.append(d)
        f = pd.concat(parts, ignore_index=True)
        f["Transaction Date"] = pd.to_datetime(f["Transaction Date"])
        for c in ("Debit Amount", "Credit Amount"):
            f[c] = pd.to_numeric(f[c], errors="coerce").fillna(0.0)
        f["Transaction Type"] = f["Transaction Type"].astype(str).str.upper().str.strip()
        return f.sort_values("Transaction Date", kind="stable").reset_index(drop=True)

    def _features(self, f):
        """Causal numeric features: each row sees only itself and earlier rows."""
        sa = f["Credit Amount"] - f["Debit Amount"]
        dates = f["Transaction Date"]
        d = pd.DataFrame({"signed_amount": sa, "log_abs_amount": np.log1p(sa.abs()), "is_credit": (sa > 0).astype(int),
                          "day_of_week": dates.dt.dayofweek, "day_of_month": dates.dt.day, "month": dates.dt.month,
                          "is_month_start": dates.dt.is_month_start.astype(int), "is_month_end": dates.dt.is_month_end.astype(int)})
        if self.use_context:
            gap = dates.diff().dt.days.fillna(0.0)
            code = f["Transaction Type"].map(self.type_index_).fillna(0)
            d["days_gap"] = gap
            for lag in range(1, self.k_lags + 1):
                d[f"lag{lag}_signed_amount"] = sa.shift(lag).fillna(0.0)
                d[f"lag{lag}_log_abs_amount"] = d["log_abs_amount"].shift(lag).fillna(0.0)
                d[f"lag{lag}_days_gap"] = gap.shift(lag).fillna(0.0)
                d[f"lag{lag}_type_code"] = code.shift(lag).fillna(0)
            d["has_full_history"] = (np.arange(len(f)) >= self.k_lags).astype(int)
            s = pd.Series(sa.values, index=pd.DatetimeIndex(dates))
            for w in (7, 30):
                r = s.rolling(f"{w}D", closed="left")
                d[f"roll_sum_{w}d"] = r.sum().fillna(0.0).to_numpy()
                d[f"roll_count_{w}d"] = r.count().fillna(0.0).to_numpy()
        return d

    def _matrices(self, f, fit=False):
        text = f["Transaction Description"].map(clean_desc)
        types = f[["Transaction Type"]]
        if fit:
            self.type_index_ = {t: i + 1 for i, t in enumerate(sorted(f["Transaction Type"].unique()))}
            self.word_vec_ = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=self.word_features,
                                             sublinear_tf=True, min_df=2).fit(text)
            self.char_vec_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=self.char_features,
                                             sublinear_tf=True, min_df=2).fit(text)
            self.type_enc_ = OneHotEncoder(handle_unknown="ignore").fit(types)
        num = self._features(f)
        if fit:
            self.num_names_ = list(num.columns)
        tfidf = sparse.hstack([self.word_vec_.transform(text), self.char_vec_.transform(text)]).tocsr()
        onehot = self.type_enc_.transform(types)
        X_lgbm = sparse.hstack([sparse.csr_matrix(num[self.num_names_].to_numpy(np.float32)), onehot, tfidf]).tocsr().astype(np.float32)
        X_lr = sparse.hstack([tfidf, onehot, sparse.csr_matrix(num[["log_abs_amount", "is_credit"]].to_numpy() / [10.0, 1.0])]).tocsr()
        return X_lgbm, X_lr, num["is_credit"].to_numpy().astype(int)

    # ------------------------------------------------------------------ labels
    def map_labels(self, labels):
        """Labels outside the training class set (rare or unseen categories) become `rare_other`."""
        s = pd.Series(labels).astype(str)
        return s.where(s.isin(self.classes_), RARE).to_numpy()

    def _encode(self, labels):
        return np.array([self.class_index_[c] for c in self.map_labels(labels)])

    # ------------------------------------------------------------------ fitting
    def _fit_estimators(self, X_lgbm, X_lr, y, n_estimators, eval_set=None):
        w = (1.0 / np.bincount(y, minlength=len(self.classes_)).clip(1)) ** 0.5
        sw = (w / w[y].mean())[y]
        params = dict(self.lgbm_params, objective="multiclass", n_estimators=n_estimators, random_state=self.seed, verbose=-1)
        model = lgb.LGBMClassifier(**params)
        kw = {}
        if eval_set is not None:
            kw = dict(eval_set=[eval_set], eval_metric="multi_logloss", callbacks=[lgb.early_stopping(self.early_stopping, verbose=False)])
        self.lgbm_ = model.fit(X_lgbm, y, sample_weight=sw, **kw)
        self.lr_ = LogisticRegression(C=5.0, max_iter=2000).fit(X_lr, y, sample_weight=sw)

    def _raw_proba(self, X_lgbm, X_lr):
        n = len(self.classes_)
        def align(p, cls):
            full = np.zeros((p.shape[0], n)); full[:, cls] = p; return full
        return (align(self.lgbm_.predict_proba(X_lgbm), self.lgbm_.classes_),
                align(self.lr_.predict_proba(X_lr), self.lr_.classes_))

    def _temper(self, p):
        return _softmax(np.log(np.clip(p, 1e-12, None)) / self.temperature_)

    def _mask(self, p, is_credit):
        if not self.direction_constraint:
            return p
        allowed = self.allowed_[:, is_credit].T            # (n_rows, n_classes)
        q = p * allowed
        ok = q.sum(axis=1) > 0
        q[~ok] = p[~ok]
        return q / q.sum(axis=1, keepdims=True)

    def fit(self, train_df, val_df, label_col="Category"):
        """Fit on train; validation (with train as history) sets early stopping, blend weight, temperature, thresholds."""
        tr_f = self._frame(train_df)
        ytr_raw = train_df.loc[:, label_col].to_numpy()[tr_f["_pos"].to_numpy()]
        counts = pd.Series(ytr_raw).value_counts()
        kept = sorted(counts[counts >= self.rare_min].index)
        self.classes_ = kept + ([RARE] if (counts < self.rare_min).any() else [])
        self.class_index_ = {c: i for i, c in enumerate(self.classes_)}
        y = self._encode(ytr_raw)
        X_lgbm, X_lr, cred = self._matrices(tr_f, fit=True)
        d = (1 - cred)
        self.allowed_ = np.stack([np.bincount(y[d == 1], minlength=len(self.classes_)) > 0,
                                  np.bincount(y[cred == 1], minlength=len(self.classes_)) > 0], axis=1)  # [debit, credit]

        full = self._frame(val_df, history=train_df)
        Xv_lgbm_all, Xv_lr_all, cv_all = self._matrices(full)
        sel = (full["_pos"] >= 0).to_numpy()
        order = np.argsort(full.loc[sel, "_pos"].to_numpy())
        Xv_lgbm, Xv_lr, cv = Xv_lgbm_all[sel][order], Xv_lr_all[sel][order], cv_all[sel][order]
        yv = self._encode(val_df.loc[:, label_col].to_numpy())

        self._fit_estimators(X_lgbm, X_lr, y, self.max_estimators, eval_set=(Xv_lgbm, yv))
        self.best_iteration_ = int(self.lgbm_.best_iteration_ or self.max_estimators)
        pg, pl = self._raw_proba(Xv_lgbm, Xv_lr)
        nll = lambda p: -np.mean(np.log(np.clip(p[np.arange(len(yv)), yv], 1e-12, None)))
        self.blend_grid_ = {w: nll(w * pg + (1 - w) * pl) for w in (0.0, 0.25, 0.5, 0.75, 1.0)}
        self.blend_weight_ = min(self.blend_grid_, key=self.blend_grid_.get)
        pb = self.blend_weight_ * pg + (1 - self.blend_weight_) * pl
        self.temperature_ = 1.0
        res = minimize_scalar(lambda t: nll(_softmax(np.log(np.clip(pb, 1e-12, None)) / t)), bounds=(0.3, 5.0), method="bounded")
        self.temperature_ = float(res.x)
        p = self._mask(self._temper(pb), cv)
        self._set_thresholds(p.max(axis=1), p.argmax(axis=1) == yv)
        self.val_proba_, self.val_y_ = p, yv
        return self

    def _set_thresholds(self, conf, correct):
        grid = np.round(np.arange(0.30, 0.995, 0.01), 2)
        def first(target):
            for t in grid:
                m = conf >= t
                if m.sum() >= self.min_support and correct[m].mean() >= target:
                    return float(t)
            return float(grid[-1])
        self.t_high_ = first(self.target_accuracy)
        self.t_low_ = min(first(self.review_accuracy), self.t_high_)

    def calibrate_on(self, p_blend, y, is_credit, fit_temperature=True):
        """Re-fit temperature and routing thresholds on pooled OUT-OF-TIME predictions (blend probabilities in this
        model's class order, integer labels, direction flags). Use when one validation year is unrepresentative."""
        nll = lambda t: -np.mean(np.log(np.clip(_softmax(np.log(np.clip(p_blend, 1e-12, None)) / t)[np.arange(len(y)), y], 1e-12, None)))
        self.temperature_ = float(minimize_scalar(nll, bounds=(0.3, 5.0), method="bounded").x) if fit_temperature else 1.0
        p = self._mask(self._temper(p_blend), is_credit)
        self._set_thresholds(p.max(axis=1), p.argmax(axis=1) == y)
        self.calibration_source_ = f"pooled out-of-time predictions ({len(y)} rows), temperature {'fitted' if fit_temperature else 'not applied (T=1)'}"
        return self

    def refit_like(self, full_df, label_col="Category"):
        """Refit on all rows with the settings (trees, blend, temperature, thresholds) of this evaluated model."""
        new = TransactionCategoryClassifier(self.k_lags, self.use_context, self.rare_min, self.word_features, self.char_features,
                                            self.lgbm_params, self.max_estimators, self.early_stopping, self.target_accuracy,
                                            self.review_accuracy, self.min_support, self.direction_constraint, self.seed)
        f = new._frame(full_df)
        yraw = full_df.loc[:, label_col].to_numpy()[f["_pos"].to_numpy()]
        counts = pd.Series(yraw).value_counts()
        new.classes_ = sorted(counts[counts >= new.rare_min].index) + ([RARE] if (counts < new.rare_min).any() else [])
        new.class_index_ = {c: i for i, c in enumerate(new.classes_)}
        y = new._encode(yraw)
        X_lgbm, X_lr, cred = new._matrices(f, fit=True)
        new.allowed_ = np.stack([np.bincount(y[cred == 0], minlength=len(new.classes_)) > 0,
                                 np.bincount(y[cred == 1], minlength=len(new.classes_)) > 0], axis=1)
        new._fit_estimators(X_lgbm, X_lr, y, self.best_iteration_)
        new.best_iteration_, new.blend_weight_, new.temperature_ = self.best_iteration_, self.blend_weight_, self.temperature_
        new.t_high_, new.t_low_, new.blend_grid_ = self.t_high_, self.t_low_, self.blend_grid_
        new.calibration_source_ = getattr(self, "calibration_source_", "validation year")
        return new

    # ------------------------------------------------------------------ inference
    def _predict_arrays(self, df, history=None, return_X=False):
        if len(df) == 0:                                   # empty input -> empty, correctly shaped output
            self._check(df)
            z = np.zeros((0, len(self.classes_)))
            return (z, z, sparse.csr_matrix((0, len(self.lr_feature_names())))) if return_X else (z, z)
        f = self._frame(df, history)
        X_lgbm, X_lr, cred = self._matrices(f)
        sel = (f["_pos"] >= 0).to_numpy()
        order = np.argsort(f.loc[sel, "_pos"].to_numpy())
        X_lgbm, X_lr, cred = X_lgbm[sel][order], X_lr[sel][order], cred[sel][order]
        pg, pl = self._raw_proba(X_lgbm, X_lr)
        p_cal = self._temper(self.blend_weight_ * pg + (1 - self.blend_weight_) * pl)
        if return_X:
            return p_cal, self._mask(p_cal, cred), X_lr
        return p_cal, self._mask(p_cal, cred)

    def _explain(self, X_lr, pred_idx, k=3):
        """Top-k word / type / amount features pushing the predicted class above the class average in the
        logistic-regression component (character n-grams are used by the model but not shown: unreadable)."""
        if not hasattr(self, "_expl_names_"):
            names = np.array(self.lr_feature_names(), dtype=object)
            n_word, n_char = len(self.word_vec_.vocabulary_), len(self.char_vec_.vocabulary_)
            show = np.ones(len(names), bool); show[n_word:n_word + n_char] = False
            self._expl_names_, self._expl_show_ = names, show
            self._coef_c_ = self.lr_.coef_ - self.lr_.coef_.mean(axis=0, keepdims=True)
            self._lr_cls_pos_ = {c: i for i, c in enumerate(self.lr_.classes_)}
        X = X_lr.tocsr(); out = []
        if self._coef_c_.shape[0] == 1:          # binary logistic regression: no per-class rows to explain
            return [""] * X.shape[0]
        for r in range(X.shape[0]):
            ci = self._lr_cls_pos_.get(pred_idx[r])
            if ci is None:
                out.append(""); continue
            idx, val = X.indices[X.indptr[r]:X.indptr[r + 1]], X.data[X.indptr[r]:X.indptr[r + 1]]
            keep = self._expl_show_[idx]
            idx, val = idx[keep], val[keep]
            contrib = val * self._coef_c_[ci, idx]
            top = np.argsort(-contrib)[:k]
            out.append("; ".join(f"{self._expl_names_[idx[j]]} (+{contrib[j]:.2f})" for j in top if contrib[j] > 0))
        return out

    def predict_components(self, df, history=None):
        """Uncalibrated per-model probabilities (LightGBM, logistic regression) in input order."""
        f = self._frame(df, history)
        X_lgbm, X_lr, _ = self._matrices(f)
        sel = (f["_pos"] >= 0).to_numpy()
        o = np.argsort(f.loc[sel, "_pos"].to_numpy())
        return self._raw_proba(X_lgbm[sel][o], X_lr[sel][o])

    def lr_feature_names(self):
        return (list(self.word_vec_.get_feature_names_out()) + list(self.char_vec_.get_feature_names_out())
                + list(self.type_enc_.get_feature_names_out()) + ["log_abs_amount", "is_credit"])

    def predict_proba(self, df, history=None):
        """Calibrated class probabilities (DataFrame, index = df.index, one column per class)."""
        return pd.DataFrame(self._predict_arrays(df, history)[1], index=df.index, columns=self.classes_)

    def predict(self, df, history=None):
        return self.predict_proba(df, history).idxmax(axis=1).rename("predicted_category")

    def predict_df(self, df, history=None, top_k=3, explain=True):
        """Enriched predictions: label, confidence, top-k, margin, entropy, band, route, reason code, explanation and
        every class probability (prob_<class>)."""
        p_cal, p, X_lr = self._predict_arrays(df, history, return_X=True)
        order = np.argsort(-p, axis=1)
        k_eff = min(top_k, p.shape[1])
        top = np.take_along_axis(p, order[:, :k_eff], axis=1)
        cls = np.array(self.classes_)
        conf = top[:, 0]
        out = pd.DataFrame(index=df.index)
        out["predicted_category"] = cls[order[:, 0]]
        out["category_confidence"] = conf
        for k in range(1, k_eff):
            out[f"top{k + 1}_category"] = cls[order[:, k]]
            out[f"top{k + 1}_proba"] = top[:, k]
        out["margin"] = conf - (top[:, 1] if k_eff > 1 else 0.0)
        out["entropy"] = -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=1)
        out["confidence_band"] = np.where(conf >= self.t_high_, "high", np.where(conf >= self.t_low_, "medium", "low"))
        out["route"] = out["confidence_band"].map({"high": "auto_accept", "medium": "manual_review", "low": "unknown"})
        n_word = len(self.word_vec_.vocabulary_)
        text_known = np.asarray(X_lr[:, :n_word].getnnz(axis=1) > 0).ravel() if len(out) else np.zeros(0, bool)
        out["text_known"] = text_known
        changed = p_cal.argmax(axis=1) != p.argmax(axis=1)
        band = out["confidence_band"].to_numpy()
        out["reason_code"] = np.select(
            [changed, band == "high", ~text_known, out["margin"].to_numpy() < 0.15],
            ["direction_constraint_applied", "high_confidence", "unfamiliar_description", "low_margin_top2_close"],
            default=np.char.add(band.astype(str), "_confidence"))
        if explain:
            out["explanation"] = self._explain(X_lr, order[:, 0]) if len(out) else []
        probs = pd.DataFrame(p, index=df.index, columns=[f"prob_{c}" for c in self.classes_])
        return pd.concat([out, probs], axis=1)

    def config(self):
        return dict(classes=self.classes_, k_lags=self.k_lags, use_context=self.use_context, rare_min=self.rare_min,
                    lgbm_params=self.lgbm_params, best_iteration=self.best_iteration_, blend_weight=self.blend_weight_,
                    blend_grid={str(k): float(v) for k, v in self.blend_grid_.items()}, temperature=self.temperature_,
                    calibration_source=getattr(self, "calibration_source_", "validation year"),
                    t_high=self.t_high_, t_low=self.t_low_, direction_constraint=self.direction_constraint,
                    required_columns=REQUIRED_COLUMNS, seed=self.seed)

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
