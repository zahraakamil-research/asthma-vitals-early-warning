"""Step 13 (revision) - simple transferable comparators on the same cohort, task and alert budget: logistic regression on
last value, trend and distance to the GINA limits, and a NEWS2-style score (RR, SpO2, HR). Reviewer 2, comment 3."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

import config as C
from src import evaluate as E
pd.set_option('display.width', 250)

d = np.load(f'{C.MIMIC_DIR}/windows_12h_2h_gina2026.npz', allow_pickle=True)
mk = {'train': (d['split'] == 'train') & (d['flag'] == 0) & (d['transient'] == 0),
      'val': (d['split'] == 'val') & (d['flag'] == 0), 'test': (d['split'] == 'test') & (d['flag'] == 0)}
X, age, Y = d['X'], d['age'].astype(float), d['y'].astype(int)
te = np.where(d['split'] == 'test')[0]; flag, subj = d['flag'][te], d['subject'][te]
seg, onset = E.timeline(X[te], subj, flag, d['y'][te])
yv, yt = Y[mk['val']], Y[mk['test']]


def simple_features(x, a):
    """Last value, 12 h slope and 3 h change per channel, distance to the GINA limits (SpO2 - 92, 30 - RR), age."""
    t = np.arange(x.shape[1]) - (x.shape[1] - 1) / 2
    slope = (x * t[None, :, None]).sum(1) / (t ** 2).sum()
    last = x[:, -1]
    return np.column_stack([last, slope, last - x[:, -4], last[:, 2] - 92, 30 - last[:, 1], a])


def news2_part(x):
    """NEWS2 points from the last hour for RR, SpO2 (scale 1) and HR only (no BP, temperature, consciousness, O2), scaled to 0-1."""
    hr, rr, sp = x[:, -1, 0], x[:, -1, 1], x[:, -1, 2]
    p_rr = np.select([rr <= 8, rr <= 11, rr <= 20, rr <= 24], [3, 1, 0, 2], 3)
    p_sp = np.select([sp <= 91, sp <= 93, sp <= 95], [3, 2, 1], 0)
    p_hr = np.select([hr <= 40, hr <= 50, hr <= 90, hr <= 110, hr <= 130], [3, 1, 0, 1, 2], 3)
    return (p_rr + p_sp + p_hr) / 9.0


F = {k: simple_features(X[m], age[m]) for k, m in mk.items()}
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight={0: 1, 1: C.POS_WEIGHT}))
lr.fit(F['train'], Y[mk['train']])
P = {'Conformer': (np.load(f'{C.OUT_DIR}/conformer/val_probs.npy'), np.load(f'{C.OUT_DIR}/conformer/test_probs.npy')),
     'CatBoost': (np.load(f'{C.OUT_DIR}/catboost/val_probs.npy'), np.load(f'{C.OUT_DIR}/catboost/test_probs.npy')),
     'Logistic, last value + trend + distance': (lr.predict_proba(F['val'])[:, 1], lr.predict_proba(F['test'])[:, 1]),
     'NEWS2-style score (RR, SpO2, HR)': (news2_part(X[mk['val']]), news2_part(X[mk['test']]))}
names = list(P)
coef = pd.Series(lr[-1].coef_[0], index=[f'{a} {c}' for a in ['last', 'slope', 'change 3h'] for c in ['HR', 'RR', 'SpO2']] + ['SpO2 - 92', '30 - RR', 'age'])
print('logistic coefficients (standardised):'); print(coef.round(3).to_string())

# 1. discrimination with paired patient-level bootstrap (Conformer minus comparator)
auc_ci, diff = E.bootstrap_auc(yt, {k: v[1] for k, v in P.items()}, subj[flag == 0], ref='Conformer')
rows = [{'Model': k, 'AUC (95% CI)': f'{auc_ci[k][0]:.3f} ({auc_ci[k][1]:.3f}-{auc_ci[k][2]:.3f})',
         'Conformer minus model': '-' if k == 'Conformer' else f'{diff[k][0]:+.3f} ({diff[k][1]:+.3f} to {diff[k][2]:+.3f})'} for k in names]
print('\n1. Discrimination (test)'); print(pd.DataFrame(rows).to_string(index=False))

# 2. operating points: validation rules, and the same alert budget as the Conformer urgent level (share of hours in alarm)
budget = (P['Conformer'][0] >= 0.47).mean()
rows, cnt = [], {}
for k, (pv, pt) in P.items():
    w, u = E.pick_thresholds(pv, yv)
    tb = np.quantile(pv, 1 - budget)
    for lvl, t in [('warning (rule)', w), ('urgent (rule)', u), ('same alert budget', tb)]:
        a = pt >= t; e = E.event_metrics(a, flag, seg, onset)
        cnt[(k, lvl)] = E.per_patient_counts(a, yt, flag, seg, onset, subj)
        rows.append({'Model': k, 'Operating point': lvl, 'Threshold': round(float(t), 3), '% hours in alarm': round(100 * a.mean(), 2),
                     'Episode recall': round(e['event_recall'], 3), 'Alarm precision': round(e['alarm_precision'], 3),
                     'Episode F1': round(e['event_f1'], 3), 'False alarms/day': round(e['false_alarms_per_day'], 2),
                     'Median lead (h)': e['lead_median']})
print(f'\n2. Operating points (alert budget = {100 * budget:.2f}% of validation hours, as the Conformer at 0.47)')
print(pd.DataFrame(rows).to_string(index=False))

# 3. paired patient-level bootstrap of episode recall and F1 at the same alert budget (Conformer minus comparator)
rng = np.random.default_rng(C.SEED); n_p = len(cnt[('Conformer', 'same alert budget')]); D = {k: [] for k in names[1:]}
for _ in range(C.N_BOOT):
    ii = rng.integers(0, n_p, n_p); a = E.metrics_from_counts(cnt[('Conformer', 'same alert budget')][ii].sum(0))
    for k in D:
        b = E.metrics_from_counts(cnt[(k, 'same alert budget')][ii].sum(0))
        D[k].append((a['event_recall'] - b['event_recall'], a['event_f1'] - b['event_f1'], a['false_alarms_per_day'] - b['false_alarms_per_day']))
rows = []
for k, v in D.items():
    v = np.array(v)
    rows.append({'Comparator': k, **{f'Conformer minus model, {n}': f'{v[:, j].mean():+.3f} ({np.percentile(v[:, j], 2.5):+.3f} to {np.percentile(v[:, j], 97.5):+.3f})'
                                     for j, n in enumerate(['episode recall', 'episode F1', 'false alarms/day'])}})
print('\n3. Same alert budget, paired patient-level bootstrap'); print(pd.DataFrame(rows).to_string(index=False))
