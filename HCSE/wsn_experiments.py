#!/usr/bin/env python3
"""
Experiment pipeline for the revised manuscript:
"A Hierarchical, Cost-Sensitive Stacked Ensemble for Lightweight Intrusion
 Detection in Clustered Wireless Sensor Networks" (WSN-DS).

Experiments
  E0  Data audit (class counts, duplicates, identifier columns)
  E2  Hyperparameter optimisation (Optuna, inner CV)         -> run BEFORE E1
  E1  Main benchmark: classical ML, boosted trees, deep tabular models,
      the original ensembles (Bagging/Voting/Stacking) and the proposed HCSE
  E1b Unsupervised anomaly-detection baselines (Isolation Forest, autoencoder)
  E3  Class-imbalance strategies
  E4  Ablation study of HCSE (tiers, distillation, base learners, meta-learner,
      Tier-1 depth, target recall -> forwarding-rate trade-off)
  E5  Feature analysis (identifier shortcut check, importance, top-k retraining)
  E6  Generalisation (unseen nodes via GroupKFold, temporal hold-out)
  E7  Robustness (Gaussian noise, missing values, single-feature failure)
  E8  Deployment cost (model size, single-sample latency, throughput,
      Tier-1 C export, forwarding rate / communication saved)
  E9  Statistics (Friedman + Nemenyi, Wilcoxon-Holm, corrected resampled t-test)

Usage
  python wsn_experiments.py --data WSN-DS.csv --out results --exp all
  python wsn_experiments.py --data WSN-DS.csv --out results --exp E0,E2,E1,E9
  python wsn_experiments.py --data WSN-DS.csv --out results --exp all --quick   # smoke test

Every experiment writes CSV files (and PNG figures) to --out. results/summary.md
collects the numbers that go into the manuscript placeholders.
"""
import argparse, inspect, io, json, os, pickle, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import (StratifiedKFold, RepeatedStratifiedKFold, GroupKFold,
                                     cross_val_predict, train_test_split)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
                             recall_score, confusion_matrix, roc_auc_score)
from sklearn.utils.class_weight import compute_sample_weight, compute_class_weight
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier, AdaBoostClassifier,
                              HistGradientBoostingClassifier, BaggingClassifier, VotingClassifier,
                              StackingClassifier, IsolationForest)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

# Optional libraries --------------------------------------------------------
try:
    import xgboost as xgb
except ImportError:
    xgb = None
try:
    import lightgbm as lgb
except ImportError:
    lgb = None
try:
    import catboost as cb
except ImportError:
    cb = None
try:
    import torch, torch.nn as nn
except ImportError:
    torch = None
try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    optuna = None
try:
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import RandomOverSampler, SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    from imblearn.combine import SMOTETomek
    from imblearn.ensemble import BalancedRandomForestClassifier
except ImportError:
    ImbPipeline = None
try:
    import scikit_posthocs as sp
except ImportError:
    sp = None

CLASS_ORDER = ["Normal", "Blackhole", "Grayhole", "Flooding", "TDMA"]
NORMAL = 0
IDENTIFIER_COLS = ["id", "Time", "who CH"]   # removed in the default (deployable) feature set
SEED = 42


# =============================================================================
# Data
# =============================================================================
def load_wsnds(path, drop_identifiers=True, dedup=True, return_raw=False):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    label_col = [c for c in df.columns if c.lower().replace(" ", "") in ("attacktype", "attack_type")][0]
    df[label_col] = df[label_col].astype(str).str.strip()
    # harmonise label spellings
    mapping = {"normal": "Normal", "blackhole": "Blackhole", "grayhole": "Grayhole",
               "flooding": "Flooding", "tdma": "TDMA", "scheduling": "TDMA"}
    df[label_col] = df[label_col].str.lower().map(mapping)
    raw = df.copy()
    if dedup:
        df = df.drop_duplicates().reset_index(drop=True)
    y = df[label_col].map({c: i for i, c in enumerate(CLASS_ORDER)}).values.astype(int)
    feats = [c for c in df.columns if c != label_col]
    if drop_identifiers:
        feats = [c for c in feats if c not in IDENTIFIER_COLS]
    X = df[feats].astype(float)
    node = (df["id"].astype(np.int64) % 1000).values if "id" in df.columns else None
    tvals = df["Time"].values if "Time" in df.columns else None
    if return_raw:
        return X, y, node, tvals, raw, label_col
    return X, y, node, tvals


def stratified_subsample(X, y, n, seed=SEED, *extra):
    if n is None or n >= len(y):
        return (X, y) + tuple(extra)
    idx, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=seed)
    idx = np.sort(idx)
    out = [X.iloc[idx] if hasattr(X, "iloc") else X[idx], y[idx]]
    out += [e[idx] if e is not None else None for e in extra]
    return tuple(out)


# =============================================================================
# Metrics
# =============================================================================
def evaluate(y_true, y_pred, proba=None):
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=range(len(CLASS_ORDER)), zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }
    rec = recall_score(y_true, y_pred, average=None, labels=range(len(CLASS_ORDER)), zero_division=0)
    f1s = f1_score(y_true, y_pred, average=None, labels=range(len(CLASS_ORDER)), zero_division=0)
    for i, c in enumerate(CLASS_ORDER):
        m[f"recall_{c}"] = rec[i]
        m[f"f1_{c}"] = f1s[i]
    att_true, att_pred = y_true != NORMAL, y_pred != NORMAL
    m["detection_rate"] = att_pred[att_true].mean() if att_true.any() else np.nan
    m["false_alarm_rate"] = att_pred[~att_true].mean() if (~att_true).any() else np.nan
    if proba is not None:
        try:
            m["macro_auc_ovr"] = roc_auc_score(y_true, proba, multi_class="ovr", average="macro",
                                               labels=range(len(CLASS_ORDER)))
        except Exception:
            m["macro_auc_ovr"] = np.nan
    return m


# =============================================================================
# Deep tabular models (PyTorch) with an sklearn interface
# =============================================================================
if torch is not None:
    class _MLP(nn.Module):
        def __init__(self, d, c, h=256, p=0.1):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(p),
                                     nn.Linear(h, h // 2), nn.ReLU(), nn.Dropout(p), nn.Linear(h // 2, c))
        def forward(self, x): return self.net(x)

    class _CNN1D(nn.Module):
        def __init__(self, d, c, h=128):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(),
                                      nn.Conv1d(32, 64, 3, padding=1), nn.ReLU())
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * d, h), nn.ReLU(), nn.Linear(h, c))
        def forward(self, x): return self.head(self.conv(x.unsqueeze(1)))

    class _LSTM(nn.Module):
        def __init__(self, d, c, h=64):
            super().__init__()
            self.lstm = nn.LSTM(1, h, batch_first=True)
            self.fc = nn.Linear(h, c)
        def forward(self, x):
            _, (hn, _) = self.lstm(x.unsqueeze(-1))
            return self.fc(hn[-1])

    class _FTTransformer(nn.Module):
        """Minimal FT-Transformer (Gorishniy et al., 2021) for numerical features."""
        def __init__(self, d, c, d_token=32, n_layers=2, n_heads=4, p=0.1):
            super().__init__()
            self.W = nn.Parameter(torch.randn(d, d_token) * 0.02)
            self.b = nn.Parameter(torch.zeros(d, d_token))
            self.cls = nn.Parameter(torch.zeros(1, 1, d_token))
            layer = nn.TransformerEncoderLayer(d_token, n_heads, 2 * d_token, p, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, n_layers)
            self.head = nn.Sequential(nn.LayerNorm(d_token), nn.ReLU(), nn.Linear(d_token, c))
        def forward(self, x):
            tok = x.unsqueeze(-1) * self.W + self.b
            tok = torch.cat([self.cls.expand(len(x), -1, -1), tok], 1)
            return self.head(self.enc(tok)[:, 0])

    class _AE(nn.Module):
        def __init__(self, d, h=32, z=8):
            super().__init__()
            self.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, z))
            self.dec = nn.Sequential(nn.Linear(z, h), nn.ReLU(), nn.Linear(h, d))
        def forward(self, x): return self.dec(self.enc(x))


class TorchTabular(BaseEstimator, ClassifierMixin):
    def __init__(self, arch="mlp", epochs=20, batch_size=1024, lr=1e-3, weight_decay=1e-4,
                 hidden=256, d_token=32, n_layers=2, class_weight=None, patience=3, random_state=SEED):
        self.arch, self.epochs, self.batch_size, self.lr = arch, epochs, batch_size, lr
        self.weight_decay, self.hidden, self.d_token, self.n_layers = weight_decay, hidden, d_token, n_layers
        self.class_weight, self.patience, self.random_state = class_weight, patience, random_state

    def _net(self, d, c):
        if self.arch == "mlp": return _MLP(d, c, self.hidden)
        if self.arch == "cnn1d": return _CNN1D(d, c)
        if self.arch == "lstm": return _LSTM(d, c)
        if self.arch == "ftt": return _FTTransformer(d, c, self.d_token, self.n_layers)
        raise ValueError(self.arch)

    def fit(self, X, y, sample_weight=None):
        torch.manual_seed(self.random_state); np.random.seed(self.random_state)
        X = np.asarray(X, np.float32); y = np.asarray(y)
        self.classes_ = np.unique(y)
        yi = np.searchsorted(self.classes_, y)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-8
        Xs = (X - self.mu_) / self.sd_
        Xtr, Xva, ytr, yva = train_test_split(Xs, yi, test_size=0.1, stratify=yi, random_state=self.random_state)
        self.net_ = self._net(X.shape[1], len(self.classes_))
        w = None
        if self.class_weight == "balanced":
            w = torch.tensor(compute_class_weight("balanced", classes=np.arange(len(self.classes_)), y=ytr),
                             dtype=torch.float32)
        lossf = nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        Xt, yt = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.long)
        Xv, yv = torch.tensor(Xva), torch.tensor(yva, dtype=torch.long)
        best, best_state, bad = np.inf, None, 0
        for ep in range(self.epochs):
            self.net_.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), self.batch_size):
                b = perm[i:i + self.batch_size]
                if len(b) < 2: continue
                opt.zero_grad(); loss = lossf(self.net_(Xt[b]), yt[b]); loss.backward(); opt.step()
            self.net_.eval()
            with torch.no_grad():
                vl = float(np.mean([lossf(self.net_(Xv[i:i + 8192]), yv[i:i + 8192]).item()
                                    for i in range(0, len(Xv), 8192)]))
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience: break
        if best_state is not None: self.net_.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        Xs = (np.asarray(X, np.float32) - self.mu_) / self.sd_
        self.net_.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(Xs), 8192):
                out.append(torch.softmax(self.net_(torch.tensor(Xs[i:i + 8192])), 1).numpy())
        return np.vstack(out)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


class AEDetector:
    """Autoencoder trained on normal traffic only; anomaly score = reconstruction error."""
    def __init__(self, epochs=20, quantile=0.99, seed=SEED):
        self.epochs, self.quantile, self.seed = epochs, quantile, seed

    def fit(self, Xn):
        torch.manual_seed(self.seed)
        Xn = np.asarray(Xn, np.float32)
        self.mu_, self.sd_ = Xn.mean(0), Xn.std(0) + 1e-8
        X = torch.tensor((Xn - self.mu_) / self.sd_)
        self.net_ = _AE(X.shape[1]); opt = torch.optim.Adam(self.net_.parameters(), 1e-3)
        for _ in range(self.epochs):
            perm = torch.randperm(len(X))
            for i in range(0, len(X), 1024):
                b = X[perm[i:i + 1024]]; opt.zero_grad()
                loss = ((self.net_(b) - b) ** 2).mean(); loss.backward(); opt.step()
        self.thr_ = np.quantile(self.score(Xn), self.quantile)
        return self

    def score(self, X):
        X = torch.tensor((np.asarray(X, np.float32) - self.mu_) / self.sd_)
        self.net_.eval()
        with torch.no_grad():
            return ((self.net_(X) - X) ** 2).mean(1).numpy()


# =============================================================================
# Model zoo
# =============================================================================
def make_model(name, params=None, seed=SEED, quick=False, n_jobs=-1):
    p = dict((params or {}).get(name, {}))
    ep = 3 if quick else 15
    nest = 50 if quick else 300
    if name == "LR":
        return Pipeline([("sc", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=3000, C=p.get("C", 1.0)))])
    if name == "NB": return GaussianNB()
    if name == "DT": return DecisionTreeClassifier(random_state=seed, **p)
    if name == "KNN":
        return Pipeline([("sc", StandardScaler()), ("clf", KNeighborsClassifier(n_jobs=n_jobs, **p))])
    if name == "RF":
        return RandomForestClassifier(**{"n_estimators": nest, **p}, n_jobs=n_jobs, random_state=seed)
    if name == "ET":
        return ExtraTreesClassifier(**{"n_estimators": nest, **p}, n_jobs=n_jobs, random_state=seed)
    if name == "ADA":
        return AdaBoostClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=nest // 2, random_state=seed)
    if name == "HGB": return HistGradientBoostingClassifier(random_state=seed, **p)
    if name == "XGB" and xgb is not None:
        return xgb.XGBClassifier(**{"n_estimators": nest, "max_depth": 8, "learning_rate": 0.1,
                                    "tree_method": "hist", **p}, n_jobs=n_jobs, random_state=seed,
                                 eval_metric="mlogloss")
    if name == "LGBM" and lgb is not None:
        return lgb.LGBMClassifier(**{"n_estimators": nest, "num_leaves": 63, "learning_rate": 0.05, "min_child_samples": 20, **p},
                                  n_jobs=n_jobs, random_state=seed, verbose=-1)
    if name == "CAT" and cb is not None:
        return cb.CatBoostClassifier(**{"iterations": nest, "depth": 8, "learning_rate": 0.1, **p},
                                     random_seed=seed, verbose=0, thread_count=n_jobs if n_jobs > 0 else -1)
    if name in ("MLP", "CNN1D", "LSTM", "FTT") and torch is not None:
        heavy = name in ("LSTM", "FTT")
        return TorchTabular(arch=name.lower(), epochs=(2 if quick else 10) if heavy else ep,
                            batch_size=2048 if heavy else 1024, random_state=seed, **p)
    # ensembles exactly as in the original submission
    if name == "BAG_DT":
        return BaggingClassifier(DecisionTreeClassifier(), n_estimators=50, n_jobs=n_jobs, random_state=seed)
    if name == "VOTE_PAPER":
        return VotingClassifier([("dt", DecisionTreeClassifier(random_state=seed)),
                                 ("rf", RandomForestClassifier(100, n_jobs=n_jobs, random_state=seed)),
                                 ("knn", make_model("KNN", n_jobs=n_jobs))], voting="hard")
    if name == "STACK_PAPER":
        return StackingClassifier([("dt", DecisionTreeClassifier(random_state=seed)),
                                   ("rf", RandomForestClassifier(100, n_jobs=n_jobs, random_state=seed)),
                                   ("knn", make_model("KNN", n_jobs=n_jobs)),
                                   ("lr", make_model("LR"))],
                                  final_estimator=LogisticRegression(max_iter=3000), cv=5, n_jobs=1)
    if name == "HCSE":
        return HCSE(params=params, random_state=seed, quick=quick, **p)
    if name == "FLOWERSEC" and lgb is not None:
        return FlowerSecLGBM(params=params, random_state=seed, quick=quick)
    if name == "GXGBOOST" and xgb is not None:
        return GXGBoost(random_state=seed, quick=quick)
    return None


def fit_params(est, sw):
    """Route sample weights to estimators that accept them."""
    if sw is None: return {}
    if isinstance(est, Pipeline):
        last_name, last = est.steps[-1]
        return {f"{last_name}__sample_weight": sw} if "sample_weight" in inspect.signature(last.fit).parameters else {}
    if isinstance(est, TorchTabular): return {}
    return {"sample_weight": sw} if "sample_weight" in inspect.signature(est.fit).parameters else {}



# =============================================================================
# Re-implemented published methods
# =============================================================================
class FlowerSecLGBM(BaseEstimator, ClassifierMixin):
    """Re-implementation of Alhomoud et al. (Sensors 2026, FlowerSec): LightGBM whose features are
    ranked by mean |SHAP| (TreeSHAP via LightGBM pred_contrib) on the training fold; the top-k
    features (k = 8 in the original) are kept and the model is retrained on them."""
    def __init__(self, k=8, params=None, random_state=SEED, quick=False):
        self.k, self.params, self.random_state, self.quick = k, params, random_state, quick

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y)
        full = make_model("LGBM", self.params, self.random_state, self.quick).fit(X, y)
        rng = np.random.RandomState(self.random_state)
        sub = rng.choice(len(X), min(len(X), 20000), replace=False)
        C, F = len(np.unique(y)), X.shape[1]
        contrib = np.asarray(full.predict(X[sub], pred_contrib=True)).reshape(len(sub), C, F + 1)[:, :, :F]
        self.importance_ = np.abs(contrib).mean(axis=(0, 1))
        self.features_ = np.argsort(self.importance_)[::-1][:self.k]
        self.model_ = make_model("LGBM", self.params, self.random_state, self.quick).fit(X[:, self.features_], y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, float)[:, self.features_])

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


class GXGBoost(BaseEstimator, ClassifierMixin):
    """Re-implementation of Alqahtani et al. (Sensors 2019, GXGBoost): a genetic algorithm tunes
    XGBoost hyperparameters with validation accuracy as fitness; each individual is crossed with the
    current best and mutated (rate 0.1); 10 generations. The original names only n_estimators, so the
    genome here is n_estimators, max_depth and learning_rate. Fitness is computed on a stratified
    subsample of the training fold (ga_rows) split 75/25 for speed; the best genome is refitted on the
    whole training fold."""
    SPACE = {"n_estimators": (50, 500), "max_depth": (3, 12), "learning_rate": (0.01, 0.3)}

    def __init__(self, pop=8, gens=10, mut=0.1, ga_rows=40000, random_state=SEED, quick=False):
        self.pop, self.gens, self.mut, self.ga_rows = pop, gens, mut, ga_rows
        self.random_state, self.quick = random_state, quick

    def _gene(self, rng, key):
        lo, hi = self.SPACE[key]
        return int(rng.randint(lo, hi + 1)) if key != "learning_rate" else float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

    def _xgb(self, g):
        return xgb.XGBClassifier(**g, tree_method="hist", n_jobs=-1, random_state=self.random_state, eval_metric="mlogloss")

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y)
        rng = np.random.RandomState(self.random_state)
        pop, gens = (3, 2) if self.quick else (self.pop, self.gens)
        Xg, yg = stratified_subsample(X, y, self.ga_rows, self.random_state)
        Xa, Xb, ya, yb = train_test_split(Xg, yg, test_size=0.25, stratify=yg, random_state=self.random_state)
        cache = {}
        def fitness(g):
            key = tuple(sorted(g.items()))
            if key not in cache:
                cache[key] = accuracy_score(yb, self._xgb(g).fit(Xa, ya).predict(Xb))
            return cache[key]
        P = [{k: self._gene(rng, k) for k in self.SPACE} for _ in range(pop)]
        best = max(P, key=fitness)
        for _ in range(gens):
            new = []
            for ind in P:
                child = {k: (ind[k] if rng.rand() < 0.5 else best[k]) for k in self.SPACE}
                child = {k: (self._gene(rng, k) if rng.rand() < self.mut else v) for k, v in child.items()}
                new.append(child)
            P = new
            cand = max(P, key=fitness)
            if fitness(cand) > fitness(best): best = cand
        self.best_params_, self.best_val_acc_ = best, fitness(best)
        self.model_ = self._xgb(best).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, float))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]

# =============================================================================
# Proposed method: Hierarchical Cost-Sensitive Stacked Ensemble (HCSE)
# =============================================================================
class HCSE(BaseEstimator, ClassifierMixin):
    """
    Tier 2 (base station): cost-sensitive stacking of heterogeneous learners
        (default LightGBM + ExtraTrees + XGBoost) with a multinomial LR meta-learner
        trained on out-of-fold class probabilities.
    Tier 1 (cluster head): a shallow regression tree distilled from the Tier-2
        out-of-fold attack probability. A record is forwarded to Tier 2 only if the
        Tier-1 score exceeds tau, where tau is calibrated on out-of-fold scores so
        that at least `target_recall` of training attacks are forwarded.
    """
    def __init__(self, base="LGBM,ET,XGB", meta="lr", use_tier1=True, distill=True, tier1_depth=8,
                 target_recall=0.995, balanced=True, inner_cv=3, params=None, random_state=SEED, quick=False):
        self.base, self.meta, self.use_tier1, self.distill = base, meta, use_tier1, distill
        self.tier1_depth, self.target_recall, self.balanced = tier1_depth, target_recall, balanced
        self.inner_cv, self.params, self.random_state, self.quick = inner_cv, params, random_state, quick

    def _base_names(self):
        names = [b.strip() for b in self.base.split(",") if b.strip()]
        return [n for n in names if make_model(n, quick=True) is not None]

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.normal_idx_ = int(np.where(self.classes_ == NORMAL)[0][0])
        if self.balanced == "sqrt":
            sw = np.sqrt(compute_sample_weight("balanced", y)); sw = sw / sw.mean()
        else:
            sw = compute_sample_weight("balanced", y) if self.balanced else None
        cv = list(StratifiedKFold(self.inner_cv, shuffle=True, random_state=self.random_state).split(X, y))
        oof, self.base_ = [], []
        for n in self._base_names():
            est = make_model(n, self.params, self.random_state, self.quick)
            fp = fit_params(est, sw)
            oof.append(cross_val_predict(clone(est), X, y, cv=cv, method="predict_proba", params=fp))
            self.base_.append(est.fit(X, y, **fp))
        self.oof_, self.cv_, self.base_names_ = oof, cv, self._base_names()
        self._fit_top(X, y, oof, cv)
        return self

    def _fit_top(self, X, y, oof, cv):
        Z = np.hstack(oof)
        if self.meta == "avg":
            self.meta_ = None
            P_teacher = np.mean(oof, axis=0)
        else:
            if self.meta == "lgbm" and lgb is not None:
                self.meta_ = lgb.LGBMClassifier(n_estimators=100, num_leaves=15, verbose=-1,
                                                random_state=self.random_state,
                                                class_weight="balanced" if self.balanced is True else None)
            else:
                self.meta_ = LogisticRegression(max_iter=3000, class_weight="balanced" if self.balanced is True else None)
            P_teacher = cross_val_predict(clone(self.meta_), Z, y, cv=cv, method="predict_proba")
            self.meta_.fit(Z, y)
        if self.use_tier1:
            att = y != NORMAL
            target = (1.0 - P_teacher[:, self.normal_idx_]) if self.distill else att.astype(float)
            tree = DecisionTreeRegressor(max_depth=self.tier1_depth, min_samples_leaf=20,
                                         random_state=self.random_state)
            s = cross_val_predict(tree, X, target, cv=cv)
            sa = np.sort(s[att])
            k = int(np.floor((1.0 - self.target_recall) * len(sa)))
            self.tau_ = float(sa[min(k, len(sa) - 1)])
            self.tier1_ = tree.fit(X, target)

    def derive(self, X, y, **changes):
        """New HCSE that reuses this model's fitted base learners and out-of-fold predictions;
        only the meta-learner and Tier 1 are refitted. `base` may only remove learners."""
        m = HCSE(**self.get_params())
        m.__dict__.update({k: v for k, v in self.__dict__.items()})
        m.set_params(**changes)
        keep = [i for i, n in enumerate(self.base_names_) if n in m._base_names()]
        m.base_ = [self.base_[i] for i in keep]
        m.base_names_ = [self.base_names_[i] for i in keep]
        m._fit_top(np.asarray(X, float), np.asarray(y), [self.oof_[i] for i in keep], self.cv_)
        return m

    def __getstate__(self):                      # serialised size excludes training-time caches
        d = self.__dict__.copy(); d.pop("oof_", None); d.pop("cv_", None)
        return d

    def stack_proba(self, X):
        P = [b.predict_proba(X) for b in self.base_]
        return np.mean(P, axis=0) if self.meta_ is None else self.meta_.predict_proba(np.hstack(P))

    def tier1_flag(self, X):
        return self.tier1_.predict(np.asarray(X, float)) >= self.tau_

    def predict_proba(self, X):
        X = np.asarray(X, float)
        if not self.use_tier1:
            self.forward_rate_ = 1.0
            return self.stack_proba(X)
        flag = self.tier1_flag(X)
        self.forward_rate_ = float(flag.mean())
        P = np.zeros((len(X), len(self.classes_)))
        P[~flag, self.normal_idx_] = 1.0
        if flag.any():
            P[flag] = self.stack_proba(X[flag])
        return P

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


# =============================================================================
# Cross-validation runner
# =============================================================================
def run_cv(models, X, y, splits, out_csv, params=None, quick=False, sample_weighting=None, tag=None):
    rows = []
    X = np.asarray(X, float)
    for name in models:
        for f, (tr, te) in enumerate(splits):
            est = make_model(name, params, SEED + f, quick) if isinstance(name, str) else name[1]()
            label = name if isinstance(name, str) else name[0]
            if est is None:
                print(f"  [skip] {label}: library not installed"); break
            sw = compute_sample_weight("balanced", y[tr]) if sample_weighting == "balanced" else None
            t0 = time.perf_counter(); est.fit(X[tr], y[tr], **fit_params(est, sw)); t_fit = time.perf_counter() - t0
            t0 = time.perf_counter()
            proba = est.predict_proba(X[te]) if hasattr(est, "predict_proba") and not isinstance(est, VotingClassifier) else None
            pred = (est.classes_[proba.argmax(1)] if proba is not None else est.predict(X[te]))
            t_pred = time.perf_counter() - t0
            m = evaluate(y[te], pred, proba)
            m.update(model=label, fold=f, n_train=len(tr), n_test=len(te), train_time_s=t_fit, predict_time_ms_per_1k=1000 * t_pred / len(te) * 1000,
                     forward_rate=getattr(est, "forward_rate_", np.nan))
            if tag: m["setting"] = tag
            rows.append(m)
            print(f"  {label:<14} fold {f}: macroF1={m['macro_f1']:.4f} acc={m['accuracy']:.4f} "
                  f"fit={t_fit:.1f}s")
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


def summarise(df, by="model"):
    num = df.select_dtypes("number").columns.drop("fold", errors="ignore")
    g = df.groupby(by)[list(num)]
    s = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std"))
    return s.sort_values("macro_f1_mean", ascending=False)


def load_params(out):
    f = out / "E2_best_params.json"
    return json.loads(f.read_text()) if f.exists() else {}


# =============================================================================
# Experiments
# =============================================================================
def E0_audit(a, out):
    X, y, node, t, raw, label_col = load_wsnds(a.data, drop_identifiers=False, dedup=False, return_raw=True)
    rows = {"records_raw": len(raw), "duplicates": int(raw.duplicated().sum()),
            "features_total": raw.shape[1] - 1}
    counts = raw[label_col].value_counts()
    dedup = raw.drop_duplicates()[label_col].value_counts()
    tab = pd.DataFrame({"raw": counts, "after_dedup": dedup}).reindex(CLASS_ORDER)
    tab["share_raw_%"] = 100 * tab["raw"] / tab["raw"].sum()
    tab.to_csv(out / "E0_class_counts.csv")
    pd.Series(rows).to_csv(out / "E0_overview.csv")
    raw.drop(columns=[label_col]).describe().T.to_csv(out / "E0_feature_stats.csv")
    print(tab); print(rows)


def E2_tuning(a, out):
    if optuna is None:
        print("optuna not installed; skipping"); return
    X, y, _, _ = load_wsnds(a.data)
    X = np.asarray(X, float)
    tr, _ = next(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))  # outer fold 1 training part
    Xt, yt = stratified_subsample(X[tr], y[tr], a.tune_rows)
    inner = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(Xt, yt))

    spaces = {
        "DT": lambda t: {"max_depth": t.suggest_int("max_depth", 5, 40),
                         "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 20),
                         "criterion": t.suggest_categorical("criterion", ["gini", "entropy"])},
        "KNN": lambda t: {"n_neighbors": t.suggest_int("n_neighbors", 1, 25),
                          "weights": t.suggest_categorical("weights", ["uniform", "distance"])},
        "LR": lambda t: {"C": t.suggest_float("C", 1e-3, 1e2, log=True)},
        "RF": lambda t: {"n_estimators": t.suggest_int("n_estimators", 100, 500, step=50),
                         "max_depth": t.suggest_categorical("max_depth", [None, 10, 20, 30, 40]),
                         "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10),
                         "max_features": t.suggest_categorical("max_features", ["sqrt", "log2", 0.5])},
        "LGBM": lambda t: {"n_estimators": t.suggest_int("n_estimators", 100, 1000, step=50),
                           "num_leaves": t.suggest_int("num_leaves", 15, 255),
                           "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                           "min_child_samples": t.suggest_int("min_child_samples", 5, 100),
                           "subsample": t.suggest_float("subsample", 0.5, 1.0), "subsample_freq": 1,
                           "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0),
                           "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True)},
        "XGB": lambda t: {"n_estimators": t.suggest_int("n_estimators", 100, 1000, step=50),
                          "max_depth": t.suggest_int("max_depth", 3, 12),
                          "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                          "subsample": t.suggest_float("subsample", 0.5, 1.0),
                          "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0),
                          "min_child_weight": t.suggest_int("min_child_weight", 1, 10),
                          "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True)},
        "CAT": lambda t: {"iterations": t.suggest_int("iterations", 200, 1000, step=100),
                          "depth": t.suggest_int("depth", 4, 10),
                          "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                          "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1, 10)},
        "MLP": lambda t: {"hidden": t.suggest_categorical("hidden", [64, 128, 256, 512]),
                          "lr": t.suggest_float("lr", 1e-4, 1e-2, log=True),
                          "weight_decay": t.suggest_float("weight_decay", 1e-6, 1e-2, log=True)},
    }
    spaces["ET"] = spaces["RF"]
    spaces["FTT"] = lambda t: {"d_token": t.suggest_categorical("d_token", [16, 32, 64]),
                               "n_layers": t.suggest_int("n_layers", 1, 3),
                               "lr": t.suggest_float("lr", 1e-4, 3e-3, log=True),
                               "weight_decay": t.suggest_float("weight_decay", 1e-6, 1e-2, log=True)}
    pf = out / "E2_best_params.json"
    best = json.loads(pf.read_text()) if pf.exists() else {}
    hist = []
    only = [m.strip() for m in a.tune_models.split(",")] if a.tune_models else None
    for name, space in spaces.items():
        if only and name not in only: continue
        if make_model(name, quick=True) is None: continue
        def inner_score(p):
            sc = []
            for tr_i, va_i in inner:
                est = make_model(name, p, SEED, a.quick).fit(Xt[tr_i], yt[tr_i])
                sc.append(f1_score(yt[va_i], est.predict(Xt[va_i]), average="macro"))
            return float(np.mean(sc))
        def objective(trial):
            return inner_score({name: space(trial)})
        default_score = inner_score({})
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        t0 = time.perf_counter()
        n_tr = max(3, a.trials // 2) if name in ('CAT', 'FTT', 'MLP') else a.trials
        study.optimize(objective, n_trials=n_tr)
        best[name] = dict(study.best_params)
        if name == "LGBM": best[name]["subsample_freq"] = 1
        if default_score >= study.best_value:          # never hand a baseline worse settings than its defaults
            best[name] = {}
        hist.append({"model": name, "default_inner_macro_f1": default_score,
                     "best_inner_macro_f1": study.best_value, "gain": study.best_value - default_score, "trials": n_tr,
                     "minutes": (time.perf_counter() - t0) / 60, "best_params": json.dumps(study.best_params)})
        print(f"  {name}: inner macro-F1 {study.best_value:.4f}  {study.best_params}")
    pf.write_text(json.dumps(best, indent=2))
    hf = out / "E2_tuning_summary.csv"
    h = pd.DataFrame(hist)
    if hf.exists(): h = pd.concat([pd.read_csv(hf)[lambda d: ~d.model.isin(h.model)], h])
    h.to_csv(hf, index=False)


MAIN_MODELS = ["LR", "NB", "DT", "KNN", "RF", "ET", "ADA", "HGB", "XGB", "LGBM", "CAT",
               "MLP", "CNN1D", "LSTM", "FTT", "BAG_DT", "VOTE_PAPER", "STACK_PAPER", "FLOWERSEC", "GXGBOOST", "HCSE"]


REPEATS = 1
def outer_splits(y, quick, repeats=None):
    rep = repeats or (1 if quick else REPEATS)
    return list(RepeatedStratifiedKFold(n_splits=5, n_repeats=rep, random_state=SEED).split(np.zeros(len(y)), y))


def E1_benchmark(a, out):
    X, y, _, _ = load_wsnds(a.data)
    if a.quick: X, y = stratified_subsample(X, y, a.quick_rows)
    params = load_params(out)
    models = a.models.split(",") if a.models else MAIN_MODELS
    (out / "E1_models").mkdir(exist_ok=True)
    for mname in models:
        f = out / "E1_models" / f"{mname}.csv"
        if f.exists(): continue
        run_cv([mname], X, y, outer_splits(y, a.quick), f, params, a.quick)
    df = pd.concat([pd.read_csv(p) for p in sorted((out / "E1_models").glob("*.csv"))])
    df.to_csv(out / "E1_per_fold.csv", index=False)
    s = summarise(df); s.to_csv(out / "E1_summary.csv")
    # figure: macro-F1 with std
    fig, ax = plt.subplots(figsize=(8, 5))
    s2 = s.sort_values("macro_f1_mean")
    ax.barh(s2.index, s2["macro_f1_mean"], xerr=s2["macro_f1_std"], color="#4C72B0")
    ax.set_xlabel("Macro-F1 (mean ± s.d. over folds)"); ax.set_xlim(max(0, s2["macro_f1_mean"].min() - 0.05), 1)
    fig.tight_layout(); fig.savefig(out / "fig_E1_macroF1.png", dpi=300); plt.close(fig)
    # per-class recall heatmap
    rc = s[[f"recall_{c}_mean" for c in CLASS_ORDER]]; rc.columns = CLASS_ORDER
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(rc) + 1.5))
    im = ax.imshow(rc.values, cmap="viridis", vmin=max(0, rc.values.min()), vmax=1, aspect="auto")
    ax.set_xticks(range(len(CLASS_ORDER)), CLASS_ORDER); ax.set_yticks(range(len(rc)), rc.index)
    for i in range(rc.shape[0]):
        for j in range(rc.shape[1]):
            ax.text(j, i, f"{rc.values[i, j]:.3f}", ha="center", va="center", fontsize=7, color="w")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(out / "fig_E1_class_recall.png", dpi=300); plt.close(fig)
    # confusion matrix of HCSE on the first fold
    if "HCSE" in models and not (out / "E1_HCSE_confusion_fold1.csv").exists():
        Xa = np.asarray(X, float); tr, te = outer_splits(y, True)[0]
        m = make_model("HCSE", params, SEED, a.quick).fit(Xa[tr], y[tr])
        cm = confusion_matrix(y[te], m.predict(Xa[te]), labels=range(5))
        pd.DataFrame(cm, index=CLASS_ORDER, columns=CLASS_ORDER).to_csv(out / "E1_HCSE_confusion_fold1.csv")


def E1R_repeated(a, out, n_top=4):
    """5x3 repeated CV for HCSE and the n_top best baselines (for paired tests); reuses repeat-1 folds from E1."""
    X, y, _, _ = load_wsnds(a.data)
    if a.quick: X, y = stratified_subsample(X, y, a.quick_rows)
    params = load_params(out)
    s = pd.read_csv(out / "E1_summary.csv", index_col=0)
    top = [m for m in s.index if m != "HCSE"][:n_top] + ["HCSE"]
    splits = outer_splits(y, a.quick, repeats=3)
    base = pd.read_csv(out / "E1_per_fold.csv")
    (out / "E1R_models").mkdir(exist_ok=True)
    rows = []
    for m in top:
        f = out / "E1R_models" / f"{m}.csv"
        if not f.exists():
            run_cv([m], X, y, splits[5:], f, params, a.quick)
            d = pd.read_csv(f); d["fold"] += 5; d.to_csv(f, index=False)
        rows += [base[base.model == m], pd.read_csv(f)]
    df = pd.concat(rows); df.to_csv(out / "E1R_per_fold.csv", index=False)
    summarise(df).to_csv(out / "E1R_summary.csv")


def E1b_anomaly(a, out):
    X, y, _, _ = load_wsnds(a.data)
    if a.quick: X, y = stratified_subsample(X, y, a.quick_rows)
    X = np.asarray(X, float); rows = []
    for f, (tr, te) in enumerate(outer_splits(y, a.quick)):
        Xn = X[tr][y[tr] == NORMAL]; att = (y[te] != NORMAL).astype(int)
        dets = {"IsolationForest": None, "Autoencoder": None}
        iso = IsolationForest(n_estimators=200, contamination="auto", random_state=SEED, n_jobs=-1).fit(Xn)
        s_iso = -iso.score_samples(X[te]); thr_iso = np.quantile(-iso.score_samples(Xn), 0.99)
        dets["IsolationForest"] = (s_iso, thr_iso)
        if torch is not None:
            ae = AEDetector(epochs=3 if a.quick else 20).fit(Xn)
            dets["Autoencoder"] = (ae.score(X[te]), ae.thr_)
        for n, v in dets.items():
            if v is None: continue
            s, thr = v; pred = (s > thr).astype(int)
            rows.append({"model": n, "fold": f, "auroc": roc_auc_score(att, s),
                         "detection_rate": pred[att == 1].mean(), "false_alarm_rate": pred[att == 0].mean(),
                         "binary_f1": f1_score(att, pred)})
    df = pd.DataFrame(rows); df.to_csv(out / "E1b_anomaly_per_fold.csv", index=False)
    df.groupby("model").agg(["mean", "std"]).to_csv(out / "E1b_anomaly_summary.csv")


def E3_imbalance(a, out):
    if ImbPipeline is None:
        print("imbalanced-learn not installed; skipping"); return
    X, y = secondary_data(a)
    params = load_params(out)
    n_major = np.bincount(y).max()
    target = {c: max(int(0.2 * n_major), int((y == c).sum())) for c in np.unique(y) if c != NORMAL}
    strategies = {
        "none": lambda m: make_model(m, params, SEED, a.quick),
        "ROS": lambda m: ImbPipeline([("s", RandomOverSampler(sampling_strategy=target, random_state=SEED)),
                                      ("m", make_model(m, params, SEED, a.quick))]),
        "RUS": lambda m: ImbPipeline([("s", RandomUnderSampler(random_state=SEED)),
                                      ("m", make_model(m, params, SEED, a.quick))]),
        "SMOTE": lambda m: ImbPipeline([("s", SMOTE(sampling_strategy=target, random_state=SEED)),
                                        ("m", make_model(m, params, SEED, a.quick))]),
        "SMOTETomek": lambda m: ImbPipeline([("s", SMOTETomek(sampling_strategy=target, random_state=SEED)),
                                             ("m", make_model(m, params, SEED, a.quick))]),
    }
    rows = []
    splits = secondary_splits(y)
    for m in ["RF", "XGB", "LGBM"]:
        if make_model(m, quick=True) is None: continue
        for sname, builder in strategies.items():
            d = run_cv([(m, lambda b=builder, mm=m: b(mm))], X, y, splits, out / "_tmp.csv", tag=sname)
            d["base_model"] = m; rows.append(d)
        d = run_cv([m], X, y, splits, out / "_tmp.csv", params, a.quick, sample_weighting="balanced", tag="cost_sensitive")
        d["base_model"] = m; rows.append(d)
    d = run_cv([("BalancedRF", lambda: BalancedRandomForestClassifier(300, random_state=SEED, n_jobs=-1))],
               X, y, splits, out / "_tmp.csv", tag="balanced_bagging"); d["base_model"] = "RF"; rows.append(d)
    df = pd.concat(rows); df.to_csv(out / "E3_per_fold.csv", index=False)
    summarise(df, ["base_model", "setting"]).to_csv(out / "E3_summary.csv")
    (out / "_tmp.csv").unlink(missing_ok=True)


def secondary_data(a, keep_extra=False):
    X, y, node, t = load_wsnds(a.data)
    n = a.quick_rows if a.quick else a.sub_rows
    X, y, node, t = stratified_subsample(X, y, n, SEED, node, t)
    return (X, y, node, t) if keep_extra else (X, y)


def secondary_splits(y):
    return list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))


def E2b_design(a, out):
    """Pre-specified HCSE design study on the tuning split only (training part of outer fold 1):
    class weighting x meta-learner x target recall, chosen by inner 3-fold macro-F1."""
    X, y, _, _ = load_wsnds(a.data); X = np.asarray(X, float)
    tr, _ = next(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
    Xt, yt = stratified_subsample(X[tr], y[tr], a.quick_rows if a.quick else a.sub_rows)
    params = load_params(out); rows = []
    for f, (i, j) in enumerate(StratifiedKFold(3, shuffle=True, random_state=SEED).split(Xt, yt)):
        for w in (True, "sqrt", False):
            base = HCSE(params=params, balanced=w, random_state=SEED, quick=a.quick).fit(Xt[i], yt[i])
            for meta in ("lr", "lgbm"):
                for r in (0.995, 0.999):
                    m = base.derive(Xt[i], yt[i], meta=meta, target_recall=r)
                    P = m.predict_proba(Xt[j]); pred = m.classes_[P.argmax(1)]
                    e = evaluate(yt[j], pred, P)
                    rows.append({"weights": str(w), "meta": meta, "target_recall": r, "fold": f,
                                 "forward_rate": m.forward_rate_, **e})
                    print(f"  w={w!s:<6} meta={meta:<4} r={r} fold {f}: macroF1={e['macro_f1']:.4f} "
                          f"FAR={e['false_alarm_rate']:.4f} fwd={m.forward_rate_:.3f}")
    df = pd.DataFrame(rows); df.to_csv(out / "E2b_design_per_fold.csv", index=False)
    s = df.groupby(["weights", "meta", "target_recall"]).mean(numeric_only=True).sort_values("macro_f1", ascending=False)
    s.to_csv(out / "E2b_design_summary.csv"); print(s[["macro_f1", "false_alarm_rate", "forward_rate"]])
    w, meta, r = s.index[0]
    best = {"balanced": {"True": True, "False": False}.get(w, w), "meta": meta, "target_recall": float(r)}
    pf = out / "E2_best_params.json"
    allp = json.loads(pf.read_text()) if pf.exists() else {}
    allp["HCSE"] = best; pf.write_text(json.dumps(allp, indent=2))
    print("  chosen HCSE configuration (saved for E1 onwards):", best)


def E4_ablation(a, out):
    X, y = secondary_data(a)
    params = load_params(out); Xa = np.asarray(X, float)
    cfg = dict(params.get("HCSE", {}))        # the configuration chosen in E2b
    derived = {
        "w/o Tier-1 (stack only)": {"use_tier1": False},
        "Tier-1 hard labels (no distillation)": {"distill": False},
        "meta = average": {"meta": "avg"},
        "meta = LightGBM" if cfg.get("meta", "lr") == "lr" else "meta = logistic regression":
            {"meta": "lgbm" if cfg.get("meta", "lr") == "lr" else "lr"},
        "w/o LGBM": {"base": "ET,XGB"},
        "w/o ET": {"base": "LGBM,XGB"},
        "w/o XGB": {"base": "LGBM,ET"},
    }
    for d in (4, 6, 10, 12): derived[f"Tier-1 depth {d}"] = {"tier1_depth": d}
    for r in (0.98, 0.99, 0.995, 0.999):
        if r != cfg.get("target_recall", 0.995): derived[f"target recall {r}"] = {"target_recall": r}
    refits = {"w/o class weights": False, "fully balanced weights": True, "square-root weights": "sqrt"}
    refits = {k: v for k, v in refits.items() if v != cfg.get("balanced", True)}
    rows = []
    for f, (tr, te) in enumerate(secondary_splits(y)):
        fits = {}
        t0 = time.perf_counter()
        full = HCSE(params=params, random_state=SEED + f, quick=a.quick, **cfg).fit(Xa[tr], y[tr])
        fits["HCSE (full)"] = (full, time.perf_counter() - t0)
        for k, w in refits.items():
            t0 = time.perf_counter()
            fits[k] = (HCSE(params=params, random_state=SEED + f, quick=a.quick, **{**cfg, "balanced": w}
                            ).fit(Xa[tr], y[tr]), time.perf_counter() - t0)
        for k, ch in derived.items():
            t0 = time.perf_counter(); fits[k] = (full.derive(Xa[tr], y[tr], **ch), time.perf_counter() - t0)
        for k, (m, tfit) in fits.items():
            P = m.predict_proba(Xa[te]); pred = m.classes_[P.argmax(1)]
            r = evaluate(y[te], pred, P); r.update(model=k, fold=f, train_time_s=tfit, forward_rate=m.forward_rate_)
            rows.append(r); print(f"  {k:<38} fold {f}: macroF1={r['macro_f1']:.4f} fwd={m.forward_rate_:.3f}")
    df = pd.DataFrame(rows); df.to_csv(out / "E4_per_fold.csv", index=False)
    s = summarise(df); s.to_csv(out / "E4_summary.csv")
    tr = s.loc[[i for i in s.index if i.startswith("target recall") or i == "HCSE (full)"]]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(tr["forward_rate_mean"], tr["macro_f1_mean"], "o")
    for i, r in tr.iterrows(): ax.annotate(i.replace("target recall ", "r="), (r["forward_rate_mean"], r["macro_f1_mean"]))
    ax.set_xlabel("Fraction of records forwarded to base station"); ax.set_ylabel("Macro-F1")
    fig.tight_layout(); fig.savefig(out / "fig_E4_tradeoff.png", dpi=300); plt.close(fig)


def E5_features(a, out):
    params = load_params(out)
    rows = []
    for drop in (True, False):
        X, y, _, _ = load_wsnds(a.data, drop_identifiers=drop)
        X, y = stratified_subsample(X, y, a.quick_rows if a.quick else a.sub_rows)
        d = run_cv(["LGBM", "RF", "HCSE"], X, y, secondary_splits(y), out / "_tmp.csv", params, a.quick,
                   tag="identifier-free" if drop else "all features incl. id/Time/who CH")
        rows.append(d)
    pd.concat(rows).pipe(lambda d: summarise(d, ["setting", "model"])).to_csv(out / "E5a_identifier_check.csv")
    # importance + top-k retraining
    X, y = secondary_data(a)
    cols = list(X.columns); Xa = np.asarray(X, float)
    tr, te = secondary_splits(y)[0]
    m = make_model("LGBM", params, SEED, a.quick) or make_model("RF", params, SEED, a.quick)
    m.fit(Xa[tr], y[tr])
    sub = np.random.RandomState(SEED).choice(te, min(len(te), 20000), replace=False)
    pi = permutation_importance(m, Xa[sub], y[sub], scoring="f1_macro", n_repeats=5, random_state=SEED, n_jobs=1)
    imp = pd.DataFrame({"feature": cols, "importance_mean": pi.importances_mean, "importance_std": pi.importances_std}
                       ).sort_values("importance_mean", ascending=False)
    imp.to_csv(out / "E5b_permutation_importance.csv", index=False)
    rows = []
    for k in [4, 6, 8, 10, 12, len(cols)]:
        if k > len(cols): continue
        top = imp["feature"].iloc[:k].tolist()
        d = run_cv(["LGBM", "HCSE"], X[top], y, secondary_splits(y), out / "_tmp.csv", params, a.quick, tag=f"top-{k}")
        d["k"] = k; rows.append(d)
    summarise(pd.concat(rows), ["k", "model"]).to_csv(out / "E5c_topk.csv")
    (out / "_tmp.csv").unlink(missing_ok=True)


def E6_generalisation(a, out):
    X, y, node, tvals = secondary_data(a, keep_extra=True)
    params = load_params(out)
    models = ["RF", "XGB", "LGBM", "MLP", "STACK_PAPER", "FLOWERSEC", "HCSE"]
    res = []
    if node is not None:
        g = list(GroupKFold(3).split(np.zeros(len(y)), y, groups=node))
        res.append(run_cv(models, X, y, g, out / "_tmp.csv", params, a.quick, tag="unseen nodes (GroupKFold)"))
    if tvals is not None:
        cut = np.quantile(tvals, 0.7)
        tr, te = np.where(tvals <= cut)[0], np.where(tvals > cut)[0]
        present = set(np.unique(y[tr])) & set(np.unique(y[te]))
        print("  temporal split: classes in both periods:", [CLASS_ORDER[c] for c in sorted(present)])
        res.append(run_cv(models, X, y, [(tr, te)], out / "_tmp.csv", params, a.quick, tag="temporal hold-out (last 30%)"))
    res.append(run_cv(models, X, y, secondary_splits(y), out / "_tmp.csv", params, a.quick, tag="random stratified CV"))
    df = pd.concat(res); df.to_csv(out / "E6_per_fold.csv", index=False)
    summarise(df, ["setting", "model"]).to_csv(out / "E6_summary.csv")
    (out / "_tmp.csv").unlink(missing_ok=True)


def E7_robustness(a, out):
    X, y, _, _ = load_wsnds(a.data)
    if a.quick: X, y = stratified_subsample(X, y, a.quick_rows)
    params = load_params(out); Xa = np.asarray(X, float)
    tr, te = outer_splits(y, True)[0]
    med, sd = np.median(Xa[tr], 0), Xa[tr].std(0)
    models = {n: make_model(n, params, SEED, a.quick) for n in ["DT", "RF", "LGBM", "MLP", "STACK_PAPER", "HCSE"]}
    models = {n: m.fit(Xa[tr], y[tr]) for n, m in models.items() if m is not None}
    rows = []
    for rep in range(1 if a.quick else 5):
        rng = np.random.RandomState(rep)
        for sigma in [0, 0.05, 0.1, 0.2, 0.3]:
            Xn = Xa[te] + rng.normal(0, 1, Xa[te].shape) * sd * sigma
            for n, m in models.items():
                rows.append({"perturbation": "gaussian_noise", "level": sigma, "rep": rep, "model": n,
                             **evaluate(y[te], m.predict(Xn))})
        for p in [0, 0.05, 0.1, 0.2]:
            Xm = Xa[te].copy(); mask = rng.rand(*Xm.shape) < p
            Xm[mask] = np.broadcast_to(med, Xm.shape)[mask]      # missing -> training median
            for n, m in models.items():
                rows.append({"perturbation": "missing_values", "level": p, "rep": rep, "model": n,
                             **evaluate(y[te], m.predict(Xm))})
    for j, c in enumerate(X.columns):                            # single sensor-feature failure
        Xf = Xa[te].copy(); Xf[:, j] = med[j]
        for n, m in models.items():
            rows.append({"perturbation": "feature_failure", "level": c, "rep": 0, "model": n,
                         **evaluate(y[te], m.predict(Xf))})
    df = pd.DataFrame(rows); df.to_csv(out / "E7_robustness.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, pert in zip(axes, ["gaussian_noise", "missing_values"]):
        d = df[df.perturbation == pert].groupby(["model", "level"])["macro_f1"].mean().unstack(0)
        d.plot(ax=ax, marker="o"); ax.set_title(pert.replace("_", " ")); ax.set_ylabel("Macro-F1")
    fig.tight_layout(); fig.savefig(out / "fig_E7_robustness.png", dpi=300); plt.close(fig)
    ff = df[df.perturbation == "feature_failure"].groupby("model")["macro_f1"].agg(["mean", "min"])
    ff.to_csv(out / "E7_feature_failure_summary.csv")


def E8_deployment(a, out):
    X, y, _, _ = load_wsnds(a.data)
    if a.quick: X, y = stratified_subsample(X, y, a.quick_rows)
    params = load_params(out); Xa = np.asarray(X, float)
    tr, te = outer_splits(y, True)[0]
    rows = []
    names = ["DT", "RF", "ET", "XGB", "LGBM", "CAT", "KNN", "MLP", "FTT", "STACK_PAPER", "VOTE_PAPER", "FLOWERSEC", "GXGBOOST", "HCSE"]
    for n in names:
        m = make_model(n, params, SEED, a.quick)
        if m is None: continue
        t0 = time.perf_counter(); m.fit(Xa[tr], y[tr]); t_fit = time.perf_counter() - t0
        size = len(pickle.dumps(m))
        lat = []
        for i in te[:300 if a.quick else 1000]:
            t0 = time.perf_counter(); m.predict(Xa[i:i + 1]); lat.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); pred = m.predict(Xa[te]); thr = len(te) / (time.perf_counter() - t0)
        r = {"model": n, "train_time_s": t_fit, "model_size_kB": size / 1024,
             "latency_ms_median": 1000 * np.median(lat), "latency_ms_p95": 1000 * np.percentile(lat, 95),
             "throughput_rec_per_s": thr, **evaluate(y[te], pred)}
        if n == "HCSE":
            r["forward_rate"] = m.forward_rate_
            r["tier1_size_kB"] = len(pickle.dumps(m.tier1_)) / 1024
            r["tier1_nodes"] = m.tier1_.tree_.node_count
            lat1 = []
            for i in te[:1000]:
                t0 = time.perf_counter(); m.tier1_.predict(Xa[i:i + 1]); lat1.append(time.perf_counter() - t0)
            r["tier1_latency_ms_median"] = 1000 * np.median(lat1)
            flag = m.tier1_flag(Xa[te]); att = y[te] != NORMAL
            r["tier1_attack_recall"] = flag[att].mean(); r["tier1_normal_forwarded"] = flag[~att].mean()
            try:                                     # C code for a microcontroller (emlearn)
                import emlearn
                c_model = emlearn.convert(m.tier1_, method="inline")
                c_model.save(file=str(out / "hcse_tier1.h"), name="hcse_tier1")
                r["tier1_C_header_kB"] = os.path.getsize(out / "hcse_tier1.h") / 1024
            except Exception as e:
                print("  emlearn export skipped:", e)
        rows.append(r); print(f"  {n:<12} size={size/1024:.1f}kB  latency={r['latency_ms_median']:.3f}ms")
    df = pd.DataFrame(rows); df.to_csv(out / "E8_deployment.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(df["latency_ms_median"], df["macro_f1"])
    for _, r in df.iterrows(): ax.annotate(r["model"], (r["latency_ms_median"], r["macro_f1"]), fontsize=7)
    ax.set_xscale("log"); ax.set_xlabel("Single-record latency (ms, log scale)"); ax.set_ylabel("Macro-F1")
    fig.tight_layout(); fig.savefig(out / "fig_E8_cost_vs_f1.png", dpi=300); plt.close(fig)


def corrected_ttest(d, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test for repeated k-fold CV."""
    J = len(d); var = np.var(d, ddof=1)
    if var == 0: return np.nan, np.nan
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    return t, 2 * stats.t.sf(abs(t), J - 1)


def E9_stats(a, out, metric="macro_f1"):
    f = out / "E1_per_fold.csv"
    if not f.exists(): print("run E1 first"); return
    df = pd.read_csv(f)
    M = df.pivot_table(index="fold", columns="model", values=metric).dropna(axis=1)
    if M.shape[1] < 3: print("need at least 3 models for Friedman"); return
    chi2, p = stats.friedmanchisquare(*[M[c] for c in M.columns])
    ranks = M.rank(axis=1, ascending=False).mean().sort_values()
    k, N = M.shape[1], M.shape[0]
    q = stats.studentized_range.ppf(0.95, k, 1e6) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * N))
    res = {"friedman_chi2": chi2, "friedman_p": p, "n_models": k, "n_blocks": N, "nemenyi_CD": cd}
    pd.Series(res).to_csv(out / "E9_friedman.csv"); ranks.to_csv(out / "E9_average_ranks.csv")
    if sp is not None:
        sp.posthoc_nemenyi_friedman(M.values).set_axis(M.columns, axis=0).set_axis(M.columns, axis=1
            ).to_csv(out / "E9_nemenyi_p.csv")
    fr = out / "E1R_per_fold.csv"
    if fr.exists():
        df = pd.read_csv(fr)
        M = df.pivot_table(index="fold", columns="model", values=metric).dropna(axis=1)
    if "HCSE" in M.columns:
        rows = []
        if "n_train" in df: n_train, n_test = df["n_train"].mean(), df["n_test"].mean()
        else: n_train, n_test = 4.0, 1.0          # 5-fold CV ratio
        for c in M.columns.drop("HCSE"):
            d = (M["HCSE"] - M[c]).values
            w = stats.wilcoxon(d) if np.any(d != 0) else None
            t, pt = corrected_ttest(d, n_train, n_test)
            rows.append({"vs": c, "mean_diff": d.mean(), "wilcoxon_p": w.pvalue if w else np.nan,
                         "corrected_t": t, "corrected_t_p": pt})
        r = pd.DataFrame(rows)
        for col in ["wilcoxon_p", "corrected_t_p"]:          # Holm correction
            order = np.argsort(r[col].fillna(1).values); m = len(order); adj = np.empty(m); run = 0
            for i, j in enumerate(order):
                run = max(run, min(1, (m - i) * r[col].fillna(1).values[j])); adj[j] = run
            r[col + "_holm"] = adj
        r.sort_values("mean_diff").to_csv(out / "E9_pairwise_vs_HCSE.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 0.3 * k + 1.5))
    ax.barh(ranks.index[::-1], ranks.values[::-1], color="#55A868")
    ax.axvline(ranks.min() + cd, ls="--", c="k", label=f"best rank + CD ({cd:.2f})")
    ax.set_xlabel("Average rank (lower is better)"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "fig_E9_ranks_CD.png", dpi=300); plt.close(fig)
    print(res)


def write_summary(out):
    lines = ["# Results summary (auto-generated)\n"]
    for f in ["E0_class_counts.csv", "E2_tuning_summary.csv", "E1_summary.csv", "E1b_anomaly_summary.csv",
              "E3_summary.csv", "E4_summary.csv", "E5a_identifier_check.csv", "E5c_topk.csv", "E6_summary.csv",
              "E7_feature_failure_summary.csv", "E8_deployment.csv", "E9_friedman.csv", "E9_average_ranks.csv",
              "E9_pairwise_vs_HCSE.csv"]:
        p = out / f
        if p.exists():
            d = pd.read_csv(p)
            keep = [c for c in d.columns if not c.endswith("_std") or "macro_f1" in c][:14]
            lines += [f"\n## {f}\n", d[keep].round(4).to_markdown(index=False), "\n"]
    (out / "summary.md").write_text("\n".join(lines))


EXPS = {"E0": E0_audit, "E2": E2_tuning, "E1": E1_benchmark, "E2b": E2b_design, "E1R": E1R_repeated, "E1b": E1b_anomaly, "E3": E3_imbalance,
        "E4": E4_ablation, "E5": E5_features, "E6": E6_generalisation, "E7": E7_robustness,
        "E8": E8_deployment, "E9": E9_stats}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--exp", default="all", help="comma list, e.g. E0,E2,E1,E9 or 'all'")
    ap.add_argument("--models", default=None, help="restrict E1 to these models")
    ap.add_argument("--quick", action="store_true", help="small subsample, few epochs (smoke test)")
    ap.add_argument("--quick-rows", type=int, default=20000)
    ap.add_argument("--trials", type=int, default=25, help="Optuna trials per model (E2)")
    ap.add_argument("--tune-models", default=None, help="E2: only tune these models (merged into existing settings)")
    ap.add_argument("--sub-rows", type=int, default=100000, help="rows for secondary experiments E3-E6")
    ap.add_argument("--tune-rows", type=int, default=40000, help="rows used for tuning (E2)")
    a = ap.parse_args()
    if a.quick: a.trials, a.tune_rows = min(a.trials, 3), min(a.tune_rows, 8000)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    todo = list(EXPS) if a.exp == "all" else a.exp.split(",")
    for e in todo:
        print(f"\n===== {e} =====")
        t0 = time.perf_counter(); EXPS[e](a, out); print(f"[{e} done in {(time.perf_counter()-t0)/60:.1f} min]")
    write_summary(out)
