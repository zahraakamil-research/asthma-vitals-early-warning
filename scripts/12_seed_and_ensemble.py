"""Step 12 (revision) - seed sensitivity (Conformer seeds 1-4, CatBoost five seeds) and the ensemble versus the
weighted-loss base model with a paired patient-level bootstrap. Reviewer 1, comment 9. Retrained models are written
to outputs/seed_check and never replace the reported ones. Conformer retraining needs a GPU (about 8 min per seed on a T4)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import config as C
from src.data_mimic import load_sets
from src.models import ConformerAge
from src import train as T
from src import evaluate as E

stats = {k: np.asarray(v, dtype=np.float32) for k, v in C.NORM_STATS.items()}
d, masks, sets = load_sets(f'{C.MIMIC_DIR}/windows_12h_2h_gina2026.npz', stats)
Dtr, Dva, Dte = (T.to_tensors(sets[k]) for k in ['train', 'val', 'test'])
yv, yt = sets['val'][2].astype(int), sets['test'][2].astype(int)
te = np.where(d['split'] == 'test')[0]; flag, subj = d['flag'][te], d['subject'][te]
seg, onset = E.timeline(d['X'][te], subj, flag, d['y'][te])
REP = f'{C.OUT_DIR}/conformer'; SC = f'{C.OUT_DIR}/seed_check'


def row(name, pv, pt):
    w, u = E.pick_thresholds(pv, yv)
    ew, eu = E.event_metrics(pt >= w, flag, seg, onset), E.event_metrics(pt >= u, flag, seg, onset)
    return {'Run': name, 'Val AUC': roc_auc_score(yv, pv), 'Test AUC': roc_auc_score(yt, pt), 'Warning cutoff': w, 'Urgent cutoff': u,
            'Ep. recall warning': ew['event_recall'], 'Ep. recall urgent': eu['event_recall'], 'Alarm prec urgent': eu['alarm_precision'],
            'Ep. F1 urgent': eu['event_f1'], 'FA/day urgent': eu['false_alarms_per_day']}


# ---------- Conformer seeds ----------
rows = [row('Conformer seed 0 (reported)', np.load(f'{REP}/val_probs.npy'), np.load(f'{REP}/test_probs.npy'))]
for seed in [1, 2, 3, 4]:
    out = f'{SC}/conformer_seed{seed}'
    if not os.path.exists(f'{out}/test_probs.npy'):
        T.train_two_stage(ConformerAge, Dtr, Dva, out, seed)
        m = T.load_ensemble(ConformerAge, out)
        np.save(f'{out}/val_probs.npy', T.ensemble_predict(m, Dva)); np.save(f'{out}/test_probs.npy', T.ensemble_predict(m, Dte))
    rows.append(row(f'Conformer seed {seed}', np.load(f'{out}/val_probs.npy'), np.load(f'{out}/test_probs.npy')))

# ---------- CatBoost seeds (published settings) ----------
mk = {k: v for k, v in masks.items()}
F = {k: T.catboost_features(d['X'][m], d['age'][m]) for k, m in mk.items()}
for seed in [42, 1, 2, 3, 4]:
    from catboost import CatBoostClassifier
    cb = CatBoostClassifier(iterations=3000, learning_rate=0.05, depth=6, loss_function='Logloss', scale_pos_weight=C.POS_WEIGHT,
                            eval_metric='AUC', od_type='Iter', od_wait=100, random_seed=seed, verbose=0, thread_count=-1)
    cb.fit(F['train'], sets['train'][2], eval_set=(F['val'], yv), use_best_model=True)
    rows.append(row(f'CatBoost seed {seed} ({cb.tree_count_} trees)', cb.predict_proba(F['val'])[:, 1], cb.predict_proba(F['test'])[:, 1]))
R = pd.DataFrame(rows); pd.set_option('display.width', 250)
print(R.round(4).to_string(index=False))
for fam in ['Conformer', 'CatBoost']:
    r = R[R.Run.str.startswith(fam)].drop(columns='Run')
    print(fam, 'mean (SD):', {c: f'{r[c].mean():.4f} ({r[c].std(ddof=1):.4f})' for c in ['Test AUC', 'Ep. recall urgent', 'Ep. F1 urgent']})

# ---------- ensemble versus base model, paired patient-level bootstrap ----------
P = {}
m = ConformerAge().to(T.DEV); m.load_state_dict(torch.load(f'{REP}/base_best.pt', map_location=T.DEV)); m.eval()
P['base'] = (T.predict(m, Dva), T.predict(m, Dte))
ens = T.load_ensemble(ConformerAge, REP); P['ensemble'] = (T.ensemble_predict(ens, Dva), T.ensemble_predict(ens, Dte))
cnt = {}
for k, (pv, pt) in P.items():
    w, u = E.pick_thresholds(pv, yv)
    for lvl, t in [('warning', w), ('urgent', u)]:
        cnt[(k, lvl)] = E.per_patient_counts(pt >= t, yt, flag, seg, onset, subj)
rng = np.random.default_rng(C.SEED); n_p = len(cnt[('base', 'urgent')])
keys = ['event_recall', 'alarm_precision', 'event_f1', 'false_alarms_per_day']; D = {(l, k): [] for l in ['warning', 'urgent'] for k in keys}
for _ in range(C.N_BOOT):
    ii = rng.integers(0, n_p, n_p)
    for l in ['warning', 'urgent']:
        a, b = E.metrics_from_counts(cnt[('ensemble', l)][ii].sum(0)), E.metrics_from_counts(cnt[('base', l)][ii].sum(0))
        for k in keys:
            D[(l, k)].append(a[k] - b[k])
for (l, k), v in D.items():
    print(f'ensemble minus base | {l:7s} | {k:22s} | {np.mean(v):+.4f} ({np.percentile(v, 2.5):+.4f} to {np.percentile(v, 97.5):+.4f})')
