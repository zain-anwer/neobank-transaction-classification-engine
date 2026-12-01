"""Merchant resolution module (Team 2, step 1).

DataFrame in -> same DataFrame out with merchant columns added. Rule-based, no labels used at inference.

Layers: type_rule -> exact -> alias -> p2p_rule -> fuzzy -> cluster -> unknown.
(The dictionary is checked before the person-transfer heuristic, so a known business paid by Faster Payment
is not mistaken for a person.)

Output columns
--------------
canonical_merchant        canonical name, or one of the generic classes personal_transfer / atm_cash_withdrawal /
                          bank_internal, or 'unknown'
counterparty              stable key for "who is on the other side". Equal to canonical_merchant for named merchants;
                          for generic classes and unknowns it is the normalised description, so two different people
                          (or two unknown merchants) are never merged into one fake recurring stream downstream
match_confidence          0-1 confidence of the merchant match (1.0 for rules/exact, alias_conf for alias, score for fuzzy/cluster)
resolution_method         type_rule | p2p_rule | layer1_exact | layer2_alias | layer3_fuzzy | layer4_cluster | layer5_unknown
merchant_category         majority training Category of the merchant ('' if unknown / no history)
merchant_category_purity  share of the merchant's training rows that carry merchant_category (0 if unknown)
is_person_transfer        1 if the p2p rule fired
"""
import re
import json
import numpy as np
import pandas as pd
import joblib
from rapidfuzz import fuzz, process
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import normalize

REQUIRED_COLUMNS = ["Transaction Description", "Transaction Type"]
P2P_TYPES = {"TFR", "FPO", "FPI", "SO"}   # SO: a standing order to/from a private person
GENERIC = {"personal_transfer", "atm_cash_withdrawal", "bank_internal", "unknown"}
OUTPUT_COLUMNS = ["canonical_merchant", "counterparty", "match_confidence", "resolution_method",
                  "merchant_category", "merchant_category_purity", "is_person_transfer"]
_MONTHS = r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b"


def clean_desc(text):
    """Project-wide preliminary cleaning (lowercase, drop digits and month abbreviations)."""
    text = str(text).lower()
    text = re.sub(r"\d+", "", text)
    text = re.sub(_MONTHS, "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text if text else "unknown_desc"


def normalize_text(text, noise_tokens):
    """Strip punctuation, drop noise tokens, collapse whitespace."""
    toks = re.sub(r"[^a-z0-9\s]", " ", str(text).lower()).split()
    out = " ".join(t for t in toks if t not in noise_tokens)
    return out if out else "unknown_desc"


def temporal_split(dates, test_frac=0.20, val_frac=0.15):
    """Length-agnostic temporal split aligned to month starts.

    test       = the last ~test_frac of rows (from the first month start at or after that quantile)
    validation = the last ~val_frac of the remaining rows
    Returns (val_start, test_start) timestamps. Works for any number of rows/years; falls back to raw
    quantile dates when the data spans less than a few months.
    """
    d = pd.to_datetime(pd.Series(dates)).sort_values().reset_index(drop=True)
    if len(d) < 10:
        raise ValueError("need at least 10 rows to split")

    def boundary(sub, frac):
        q = sub.iloc[int(np.floor(len(sub) * (1 - frac)))]
        b = q.to_period("M").to_timestamp()
        if b <= sub.iloc[0] or (sub >= b).mean() > 2 * frac:   # month alignment too coarse for short data
            b = q.normalize()
        return b

    test_start = boundary(d, test_frac)
    pre = d[d < test_start]
    val_start = boundary(pre, val_frac / (1 - test_frac))
    return val_start, test_start


class MerchantResolver:
    def __init__(self, alias_dict, noise_tokens, merchant_indicators, type_rules=None,
                 fuzzy_t=85.0, cluster_dist=0.5, assign_sim=0.7, alias_conf=0.95,
                 fuzzy_scorer="token_sort_ratio", fuzzy_min_len=4):
        self.noise_tokens = set(noise_tokens)
        self.merchant_indicators = set(merchant_indicators)
        self.type_rules = {k.upper(): v for k, v in dict(type_rules or {}).items()}
        self.fuzzy_t, self.cluster_dist, self.assign_sim, self.alias_conf = fuzzy_t, cluster_dist, assign_sim, alias_conf
        # token_sort_ratio (not token_set_ratio): a subset string such as 'k' must not score 100 against 't k maxx'
        self.fuzzy_scorer, self.fuzzy_min_len = fuzzy_scorer, fuzzy_min_len
        self.set_aliases(alias_dict)
        self.category_map, self.category_purity = {}, {}
        self.vectorizer = self.centroids = self.cluster_names = None
        self.pruned_aliases_ = []

    # ------------------------------------------------------------------ dictionary
    def set_aliases(self, alias_dict):
        self.alias_dict = {c: list(a) for c, a in alias_dict.items()}
        self.exact_map = {a: c for c, al in self.alias_dict.items() for a in al + [c]}
        self._alias_patterns = sorted(   # longest alias first, so 'amazon svcs' is tried before 'amazon'
            [(c, a, re.compile(r"\b" + re.escape(a) + r"\b")) for c, al in self.alias_dict.items() for a in al + [c] if len(a) >= 3],
            key=lambda x: -len(x[1]))
        self._fuzzy_choices = [a for a in self.exact_map if len(a) >= 4]
        self._fuzzy_canon = [self.exact_map[a] for a in self._fuzzy_choices]
        self._cache = {}

    def prune_aliases(self, normalized_strings):
        """Keep only aliases that occur in the fitting data (so nothing is learned from the future)."""
        corpus = pd.Series(list(normalized_strings)).drop_duplicates()
        kept, dropped = {}, []
        for canon, aliases in self.alias_dict.items():
            ok = []
            for a in aliases:
                found = corpus.eq(a).any() if len(a) < 3 else corpus.str.contains(r"\b" + re.escape(a) + r"\b", regex=True).any()
                if found:
                    ok.append(a)
                else:
                    dropped.append((canon, a))
            if ok:
                kept[canon] = ok
        self.pruned_aliases_ = dropped
        self.set_aliases(kept)
        return self.pruned_aliases_

    # ------------------------------------------------------------------ helpers
    def norm(self, cleaned):
        return normalize_text(cleaned, self.noise_tokens)

    def is_p2p(self, cleaned, tx_type):
        if str(tx_type).upper().strip() not in P2P_TYPES:
            return False
        return len(cleaned.split()) <= 3 and not any(i in cleaned for i in self.merchant_indicators)

    def fuzzy_best(self, n):
        if not self._fuzzy_choices or len(n) < self.fuzzy_min_len:
            return None, 0.0
        r = process.extractOne(n, self._fuzzy_choices, scorer=getattr(fuzz, self.fuzzy_scorer))
        return (self._fuzzy_canon[r[2]], float(r[1])) if r else (None, 0.0)

    # ------------------------------------------------------------------ fitting (training data only)
    def fit_clustering(self, strings):
        uniq = list(dict.fromkeys(strings))
        self._cache = {}
        if not uniq:
            self.vectorizer = self.centroids = self.cluster_names = None
            return
        freq = pd.Series(list(strings)).value_counts()
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        X = self.vectorizer.fit_transform(uniq)
        if len(uniq) < 2:
            self.centroids, self.cluster_names = normalize(X.toarray()), uniq
            return
        labels = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                         distance_threshold=self.cluster_dist).fit_predict(X.toarray())
        cents, names = [], []
        for lab in sorted(set(labels)):
            idx = np.where(labels == lab)[0]
            members = [uniq[i] for i in idx]
            names.append(max(members, key=lambda m: (freq[m], m)))       # most frequent member names the cluster
            cents.append(np.asarray(X[idx].mean(axis=0)))
        self.centroids = normalize(np.vstack(cents))
        self.cluster_names = names

    def fit_categories(self, df, cat_col="Category", min_rows=1):
        """Merchant -> majority training Category and its purity (from the resolver's own training resolutions)."""
        res = self.resolve_df(df, add_category=False)
        tmp = pd.DataFrame({"m": res["canonical_merchant"].values, "c": df[cat_col].astype(str).values})
        tmp = tmp[tmp.m != "unknown"]
        self.category_map, self.category_purity = {}, {}
        for m, g in tmp.groupby("m"):
            if len(g) < min_rows:
                continue
            vc = g.c.value_counts()
            self.category_map[m] = vc.index[0]
            self.category_purity[m] = float(vc.iloc[0] / len(g))
        self.category_support_ = tmp.m.value_counts().to_dict()

    # ------------------------------------------------------------------ resolution
    def resolve_one(self, cleaned, tx_type, max_layer=5):
        """max_layer: 1=rules+exact, 2=+alias, 3=+fuzzy, 4/5=+cluster (used for ablation)."""
        t = str(tx_type).upper().strip()
        if t in self.type_rules:
            return self.type_rules[t], 1.0, "type_rule"
        n = self.norm(cleaned)
        if n in self.exact_map:                       # a known merchant beats the person heuristic
            return self.exact_map[n], 1.0, "layer1_exact"
        if max_layer >= 2:
            for canon, alias, pat in self._alias_patterns:
                if pat.search(n):
                    return canon, self.alias_conf, "layer2_alias"
        if self.is_p2p(cleaned, t):
            return "personal_transfer", 1.0, "p2p_rule"
        if max_layer >= 3:
            best, score = self.fuzzy_best(n)
            if best is not None and score >= self.fuzzy_t:
                return best, round(score / 100.0, 3), "layer3_fuzzy"
        if max_layer >= 4 and self.centroids is not None:
            sims = np.asarray(normalize(self.vectorizer.transform([n])) @ self.centroids.T).ravel()
            j = int(sims.argmax())
            if sims[j] >= self.assign_sim:
                return self.cluster_names[j], round(float(sims[j]), 3), "layer4_cluster"
        return "unknown", 0.0, "layer5_unknown"

    def resolve_df(self, df, max_layer=5, add_category=True, cleaned=None):
        """Resolve every row. Work is done once per unique (cleaned description, type) pair, so cost grows with
        the number of distinct strings, not the number of rows."""
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        cl = (df["Transaction Description"].map(clean_desc) if cleaned is None else cleaned).astype(str)
        tt = df["Transaction Type"].astype(str).str.upper().str.strip()
        keys = pd.Series(list(zip(cl, tt)), index=df.index)
        out_map = {}
        for k in pd.unique(keys):
            ck = (k, max_layer)
            if ck not in self._cache:
                m, conf, meth = self.resolve_one(k[0], k[1], max_layer)
                cp = m if m not in GENERIC else self.norm(k[0])
                self._cache[ck] = (m, cp, conf, meth)
            out_map[k] = self._cache[ck]
        vals = [out_map[k] for k in keys]
        out = pd.DataFrame(vals, columns=["canonical_merchant", "counterparty", "match_confidence", "resolution_method"], index=df.index)
        if add_category:
            out["merchant_category"] = out.canonical_merchant.map(self.category_map).fillna("")
            out["merchant_category_purity"] = out.canonical_merchant.map(self.category_purity).fillna(0.0).astype(float)
            unk = out.canonical_merchant.eq("unknown")
            out.loc[unk, "merchant_category"], out.loc[unk, "merchant_category_purity"] = "", 0.0
        out["is_person_transfer"] = (out.resolution_method == "p2p_rule").astype(int)
        return out

    def transform(self, df):
        """Public API: return a copy of df with the merchant columns added (existing ones are replaced)."""
        res = self.resolve_df(df)
        return pd.concat([df.drop(columns=[c for c in OUTPUT_COLUMNS if c in df.columns]), res[OUTPUT_COLUMNS]], axis=1)

    # ------------------------------------------------------------------ persistence
    def config(self):
        return dict(ALIAS_DICTIONARY=self.alias_dict, NOISE_TOKENS=sorted(self.noise_tokens),
                    MERCHANT_INDICATORS=sorted(self.merchant_indicators), TYPE_RULES=self.type_rules,
                    FUZZY_T=self.fuzzy_t, FUZZY_SCORER=self.fuzzy_scorer, FUZZY_MIN_LEN=self.fuzzy_min_len, CLUSTER_DIST=self.cluster_dist, ASSIGN_SIM=self.assign_sim,
                    ALIAS_CONF=self.alias_conf, n_clusters=len(self.cluster_names or []),
                    n_merchant_categories=len(self.category_map), pruned_aliases=self.pruned_aliases_)

    def save(self, path, config_path=None):
        self._cache = {}
        joblib.dump(self, path)
        if config_path:
            json.dump(self.config(), open(config_path, "w"), indent=2, default=str)

    @staticmethod
    def load(path):
        r = joblib.load(path)
        r._cache = {}
        return r
