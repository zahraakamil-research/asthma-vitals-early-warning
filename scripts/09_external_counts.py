"""Step 9 (revision) - Table 9 and Section 4.9 from unrounded counts: hour-level contingency counts, alarm counts,
Wilson intervals and the stay-level AUC interval on eICU. Reviewer 1, comment 4. Run after scripts/04_external_eicu.py."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

import config as C
from src import data_eicu as DE
from src import evaluate as E
from src.gina_rule import gina_warning_tier

e = dict(np.load(f'{C.EICU_DIR}/eicu_windows_12h_2h_gina2026.npz', allow_pickle=True))
em = e['flag'] == 0; y = e['y'][em]
p = np.load(f'{C.EICU_DIR}/eicu_conformer_probs.npy').astype(np.float64)
print(f"evaluated windows {em.sum()} | episodes {y.sum()} | stays {len(np.unique(e['stay'][em]))} | patients {len(np.unique(e['patient'][em]))}")
auc_ci, _ = E.bootstrap_auc(y, {'Conformer': p}, e['stay'][em])
print(f"\nAUC {auc_ci['Conformer'][0]:.4f} (stay-level bootstrap, 2,000 resamples: {auc_ci['Conformer'][1]:.4f}-{auc_ci['Conformer'][2]:.4f})")

# hour-level contingency counts
rows = []
for t in [0.30, 0.47]:
    a = p >= t
    tp, fp, fn, tn = int((a & (y == 1)).sum()), int((a & (y == 0)).sum()), int((~a & (y == 1)).sum()), int((~a & (y == 0)).sum())
    pr, rc = tp / (tp + fp), tp / (tp + fn)
    rows.append({'Threshold': t, 'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn, 'Accuracy': (tp + tn) / len(y),
                 'Specificity': tn / (tn + fp), 'Precision': pr, 'Recall': rc, 'F1': 2 * pr * rc / (pr + rc)})
pd.set_option('display.width', 250); pd.set_option('display.float_format', '{:.4f}'.format)
print('\nHour level (eICU evaluated windows)'); print(pd.DataFrame(rows).to_string(index=False))

# episode level: alarm counts and unrounded metrics (same definitions as the paper)
seg, onset = E.timeline(e['X'], e['stay'], e['flag'], e['y'])
rw = gina_warning_tier(e['X'][em][:, -1])
cfg = [('Conformer >= 0.30 (warning)', p >= 0.30), ('Conformer >= 0.47 (urgent)', p >= 0.47),
       ('Rule warning level', rw), ('Rule warning or Conformer urgent (0.47)', rw | (p >= 0.47)),
       ('Fused, warning or higher (0.30)', rw | (p >= 0.30))]
rows = []
for name, a in cfg:
    r = E.event_metrics(a, e['flag'], seg, onset)
    al = np.zeros(len(e['flag']), bool); al[em] = a
    R = TR = 0
    for s in np.unique(seg):
        idx = np.where(seg == s)[0]
        _, _, r_, t_ = E._segment_events(al[idx], np.where(onset[idx])[0] + 1)
        R += r_; TR += t_
    lo, hi = E.wilson_ci(r['detected'], r['episodes'])
    rows.append({'Configuration': name, 'Detected': r['detected'], 'Episodes': r['episodes'],
                 'Episode recall': r['event_recall'], 'Wilson 95% CI': f'{lo:.4f}-{hi:.4f}',
                 'Alarm runs': R, 'True alarms': TR, 'False alarms': R - TR,
                 'Alarm precision': r['alarm_precision'], 'Episode F1': r['event_f1'],
                 'Patient-days': em.sum() / 24, 'False alarms/day': r['false_alarms_per_day'],
                 'Lead median (IQR)': f"{r['lead_median']:.0f} ({r['lead_q1']:.0f}-{r['lead_q3']:.0f})"})
t = pd.DataFrame(rows).set_index('Configuration').T
print('\nEpisode level (eICU)'); print(t.to_string())
