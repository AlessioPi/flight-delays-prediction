"""Shared code for the WP3 modelling notebooks (Team D, JetBlue missed-connection project).

Every notebook does:
    import sys; sys.path.append('/content/drive/MyDrive/Data-Analysis-EIT/wp3_code')
    import wp3_common as wc
    train, val = wc.load_features('train'), wc.load_features('val')
    ...
    wc.log_result('02.1', 'Naive baseline', y_val, pred, model='rule', groups=[], notebook='02')
    wc.results_table()

so all results land in ONE ablation table (wp3_results/ablation_results.csv) and are computed in the same way.
"""
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = '/content/drive/MyDrive/Data-Analysis-EIT'
CURATED = f'{ROOT}/curated_data'
FEATURES = f'{ROOT}/wp3_features'
RESULTS = f'{ROOT}/wp3_results'
RESULTS_FILE = f'{RESULTS}/ablation_results.csv'

TARGET = 'ARR_DELAY'
KEY_COLS = ['FL_DATE', 'OP_CARRIER_FL_NUM', 'ORIGIN']
LATE_MIN = 30           # 'late' threshold used by the WP1 KPI (and for the alert-style metrics below)


def set_root(root):
    """Point the module at another folder (used for local tests)."""
    global ROOT, CURATED, FEATURES, RESULTS, RESULTS_FILE
    ROOT = root
    CURATED, FEATURES, RESULTS = f'{root}/curated_data', f'{root}/wp3_features', f'{root}/wp3_results'
    RESULTS_FILE = f'{RESULTS}/ablation_results.csv'


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
def load_features(split):
    """Modelling table of one split (completed flights only), built by notebook 01."""
    return pd.read_parquet(f'{FEATURES}/features_{split}.parquet')


def registry():
    """Feature registry: one row per column with its group, kind (num/cat) and availability."""
    return pd.read_csv(f'{FEATURES}/feature_registry.csv')


def columns(groups, kind=None):
    """Feature columns of the given groups, in registry order. kind = 'num', 'cat' or None (both)."""
    r = registry()
    r = r[r.group.isin(groups)]
    if kind:
        r = r[r.kind == kind]
    return r.column.tolist()


def assert_no_leakage(cols):
    """Stop if any column is not allowed as a model feature (post-wheels-off, target, unknown)."""
    r = registry().set_index('column')
    unknown = [c for c in cols if c not in r.index]
    banned = [c for c in cols if c in r.index and not r.loc[c, 'model_feature_allowed']]
    if unknown or banned:
        raise ValueError(f'Leakage check failed. Not in registry: {unknown}. Not allowed: {banned}')
    return True


# ----------------------------------------------------------------------------------------------
# Metrics: same function for every model, so the ablation table is comparable
# ----------------------------------------------------------------------------------------------
def metrics(y, pred):
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    err = pred - y
    late, flag = y > LATE_MIN, pred > LATE_MIN
    tp = int((late & flag).sum())
    return {
        'MAE': float(np.mean(np.abs(err))),
        'RMSE': float(np.sqrt(np.mean(err ** 2))),
        'MedAE': float(np.median(np.abs(err))),
        'bias': float(np.mean(err)),                                     # > 0 = predicts too late on average
        'MAE_late': float(np.mean(np.abs(err[late]))) if late.any() else np.nan,   # flights really > 30 min late
        'within_15': float(np.mean(np.abs(err) <= 15)),
        'late_recall': tp / max(int(late.sum()), 1),                     # late flights the model calls late
        'late_precision': tp / max(int(flag.sum()), 1),                  # of the flights called late, really late
    }


def log_result(step, description, y, pred, model, groups, notebook, encoding='-', n_features=None,
               fit_seconds=None, params=None, notes=''):
    """Compute metrics on the validation set and upsert one row of the ablation table (keyed by step)."""
    os.makedirs(RESULTS, exist_ok=True)
    row = {'step': str(step), 'notebook': notebook, 'description': description, 'model': model,
           'groups': '+'.join(groups) if groups else '-', 'encoding': encoding,
           'n_features': n_features, 'n_eval': int(len(y)), **metrics(y, pred),
           'fit_seconds': None if fit_seconds is None else round(fit_seconds, 1),
           'params': json.dumps(params) if params else '', 'notes': notes,
           'logged_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    table = pd.read_csv(RESULTS_FILE, dtype={'step': str}) if os.path.exists(RESULTS_FILE) else pd.DataFrame()
    if len(table):
        table = table[table.step != row['step']]
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    table = table.sort_values('step', key=lambda s: s.map(_step_key)).reset_index(drop=True)
    table.to_csv(RESULTS_FILE, index=False)
    return row


def _step_key(s):
    return tuple(int(p) if p.isdigit() else p for p in str(s).split('.'))


def results_table(cols=('step', 'description', 'model', 'groups', 'encoding', 'n_features',
                        'MAE', 'RMSE', 'MAE_late', 'within_15', 'late_recall', 'late_precision', 'bias',
                        'fit_seconds')):
    """Ablation table with the change in MAE vs the naive baseline (step 02.1) and vs the previous row."""
    t = pd.read_csv(RESULTS_FILE, dtype={'step': str})
    t = t.sort_values('step', key=lambda s: s.map(_step_key)).reset_index(drop=True)
    base = t.loc[t.step == '02.1', 'MAE']
    if len(base):
        t['MAE_vs_naive_%'] = (100 * (t.MAE / base.iloc[0] - 1)).round(1)
    t['MAE_vs_prev'] = t.MAE.diff().round(3)
    keep = [c for c in cols if c in t] + [c for c in ['MAE_vs_naive_%', 'MAE_vs_prev'] if c in t]
    return t[keep].round(3)


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.seconds = time.time() - self.t0
