"""Categorical encodings for the WP3 ablation (notebook 03 compares them; 04-07 reuse the winner).

    import wp3_encoding as we
    Xtr, Xother = we.encode('target', train, {'val': val}, ['ORIGIN', 'DEST', 'ROUTE'])

Every encoder is fitted on TRAIN only. Categories unseen in train get a neutral value
(ordinal -1, frequency 0, target encoding = train prior, native = missing, one-hot = all zeros).
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

KINDS = ['ordinal', 'frequency', 'target', 'native', 'onehot']


def _resid(df):
    # what is left after the naive baseline: the quantity the ids should explain
    return (df['ARR_DELAY'] - df['DEP_DELAY']).astype(float)


def _target_map(keys, values, smoothing, prior):
    g = pd.DataFrame({'k': keys.to_numpy(), 'v': values.to_numpy()}).groupby('k').v.agg(['sum', 'count'])
    return (g['sum'] + smoothing * prior) / (g['count'] + smoothing)


def encode(kind, train, others, cols, smoothing=50, n_folds=5, min_frequency=50):
    """Return (train_encoded, {name: encoded}) DataFrames holding only the encoded columns."""
    others = others or {}
    out_tr, out_o = pd.DataFrame(index=train.index), {n: pd.DataFrame(index=d.index) for n, d in others.items()}

    if kind == 'ordinal':
        for c in cols:
            cats = {v: i for i, v in enumerate(sorted(train[c].unique()))}
            out_tr[f'{c}_ord'] = train[c].map(cats).astype('float32')
            for n, d in others.items():
                out_o[n][f'{c}_ord'] = d[c].map(cats).fillna(-1).astype('float32')

    elif kind == 'frequency':
        for c in cols:
            freq = train[c].value_counts()
            out_tr[f'{c}_freq'] = train[c].map(freq).astype('float32')
            for n, d in others.items():
                out_o[n][f'{c}_freq'] = d[c].map(freq).fillna(0).astype('float32')

    elif kind == 'target':
        # mean residual per category, smoothed towards the train mean; out-of-fold on train
        r = _resid(train)
        prior = float(r.mean())
        groups = train['FL_DATE'].dt.isocalendar().week.astype(int).to_numpy()  # folds by week: no same-day leakage
        if len(np.unique(groups)) < n_folds:                                   # tiny samples only
            groups = train['FL_DATE'].dt.dayofyear.to_numpy()
        folds = list(GroupKFold(n_splits=n_folds).split(train, groups=groups))
        for c in cols:
            oof = np.full(len(train), prior, dtype='float64')
            for fit_idx, enc_idx in folds:
                m = _target_map(train[c].iloc[fit_idx], r.iloc[fit_idx], smoothing, prior)
                oof[enc_idx] = train[c].iloc[enc_idx].map(m).fillna(prior).to_numpy()
            out_tr[f'{c}_te'] = oof.astype('float32')
            full = _target_map(train[c], r, smoothing, prior)
            for n, d in others.items():
                out_o[n][f'{c}_te'] = d[c].map(full).fillna(prior).astype('float32')

    elif kind == 'native':
        for c in cols:
            cats = pd.CategoricalDtype(sorted(train[c].unique()))
            out_tr[c] = train[c].astype(cats)
            for n, d in others.items():
                out_o[n][c] = d[c].astype(cats)          # unseen -> NaN

    elif kind == 'onehot':
        for c in cols:
            keep = train[c].value_counts()
            keep = keep[keep >= min_frequency].index
            for v in keep:
                out_tr[f'{c}={v}'] = (train[c] == v).astype('uint8')
                for n, d in others.items():
                    out_o[n][f'{c}={v}'] = (d[c] == v).astype('uint8')
    else:
        raise ValueError(f'unknown encoding {kind}; choose from {KINDS}')
    return out_tr, out_o
