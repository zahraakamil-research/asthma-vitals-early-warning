"""Step 8 (revision) - alarm timing and matching audit (Section 3.10), explicit severity mapping of the fusion rows
(Table 6) and replay of the full workflow on every monitored hour, including hours when the model gate is closed.
Reviewer 1, comments 2 and 3."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

import config as C
from src import evaluate as E
from src.gina_rule import gina_warning_tier, gina_severe
LB = C.LOOKBACK_H
pd.set_option('display.width', 250)

d = dict(np.load(f'{C.MIMIC_DIR}/windows_12h_2h_gina2026.npz', allow_pickle=True))
p = np.load(f'{C.OUT_DIR}/conformer/test_probs.npy')
te = np.where(d['split'] == 'test')[0]
X, flag, y, subj, stay, end = (d[k][te] for k in ['X', 'flag', 'y', 'subject', 'stay', 'end'])
seg, onset = E.timeline(X, subj, flag, y)
ev = flag == 0
rule = gina_warning_tier(X[ev][:, -1]); ru = gina_severe(X[ev][:, -1][:, None, :])[:, 0]

# ---------- A. timing audit (pre-onset detection by lead time; detection at onset) ----------
configs = {'Conformer 0.30': p >= 0.30, 'Conformer 0.47': p >= 0.47, 'Rule warning tier': rule,
           'Fusion 0.47': rule | (p >= 0.47), 'Fusion 0.30': rule | (p >= 0.30)}
sev_last = gina_severe(X[:, -1][:, None, :])[:, 0]
rows = []
for name, a_used in configs.items():
    al = np.zeros(len(flag), bool)
    al[flag == 0] = a_used
    n_on = det = trunc = det_win1 = det_win2 = det_old_run = on_onset = 0
    leads, multi_runs, runs_total = [], 0, 0
    for s in np.unique(seg):
        idx = np.where(seg == s)[0]
        a = al[idx]
        ons = np.where(onset[idx])[0] + 1          # position of the onset window (last input hour = onset hour)
        # alarm runs (start, end) and how many onsets each run precedes within 1-6 h
        k = 0
        while k < len(a):
            if a[k]:
                e = k
                while e + 1 < len(a) and a[e + 1]:
                    e += 1
                runs_total += 1
                hit = [oh for oh in ons if any(1 <= oh - t <= 6 for t in range(k, e + 1))]
                multi_runs += len(hit) >= 2
                k = e + 1
            else:
                k += 1
        for oh in ons:
            n_on += 1
            trunc += oh < 6
            if oh < len(idx) and sev_last[idx[oh]]:
                on_onset += 1                      # rule (urgent) fires on the onset hour itself
            js = [j for j in range(max(0, oh - 6), oh) if a[j]]
            if not js:
                continue
            det += 1
            leads.append(oh - js[0])
            det_win1 += a[oh - 1]                   # the positive window itself (target horizon = onset hour and next)
            det_win2 += a[oh - 1] or (oh >= 2 and a[oh - 2])
            st = js[0]
            while st > 0 and a[st - 1]:
                st -= 1
            det_old_run += st < oh - 6              # credited by a run that began more than 6 h before onset
    L = np.array(leads)
    rows.append({'Configuration': name, 'Onsets': n_on,
                 'Pre-onset detected (6 h look-back)': f'{det} ({det / n_on:.3f})',
                 'Pre-onset, alarm in the positive window (lead 1 h)': f'{det_win1} ({det_win1 / n_on:.3f})',
                 'Pre-onset, alarm within 2 h before onset': f'{det_win2} ({det_win2 / n_on:.3f})',
                 'Lead 1 / 2 / 3 / 4 / 5 / 6 h': ' / '.join(str((L == h).sum()) for h in range(1, 7)),
                 'Lead median (IQR)': f'{np.median(L):.0f} ({np.percentile(L, 25):.0f}-{np.percentile(L, 75):.0f})',
                 'Credited by a run begun > 6 h before onset': det_old_run,
                 'Alarm runs / runs preceding >= 2 onsets': f'{runs_total} / {multi_runs}',
                 'Onsets with look-back < 6 h (segment start)': trunc,
                 'On-onset (rule urgent at onset hour)': f'{on_onset} ({on_onset / n_on:.3f})'})
print(pd.DataFrame(rows).set_index('Configuration').T.to_string())

# ---------- B. level counted by each branch, same timeline and denominators ----------
rows = []
for name, lvl, a in [('Rule, warning level', 'Warning', rule), ('Rule, urgent level', 'Urgent', ru),
                     ('Conformer >= 0.30', 'Warning', p >= 0.30), ('Conformer >= 0.47', 'Urgent', p >= 0.47),
                     ('Fused, warning or higher', 'Warning or higher', rule | ru | (p >= 0.30)),
                     ('Fused, urgent', 'Urgent', ru | (p >= 0.47)),
                     ('Rule warning or Conformer urgent (0.47)', 'Mixed', rule | (p >= 0.47))]:
    e = E.event_metrics(a, flag, seg, onset)
    rows.append({'Configuration': name, 'Level': lvl, 'Eligible hours': int(ev.sum()), 'Patient-days': round(ev.sum() / 24, 1),
                 'Detected': f"{e['detected']}/{e['episodes']}", 'Recall': round(e['event_recall'], 3),
                 'Alarm precision': round(e['alarm_precision'], 3), 'F1': round(e['event_f1'], 3),
                 'False alarms/day': round(e['false_alarms_per_day'], 2)})
print(pd.DataFrame(rows).to_string(index=False))

# ---------- C. full workflow on every hour of the test stays ----------
vh = pd.read_parquet(f'{C.MIMIC_DIR}/vitals_hourly.parquet')
prob = dict(zip(zip(stay[ev].tolist(), end[ev].tolist()), p.tolist()))
flagged = set(zip(stay[~ev].tolist(), end[~ev].tolist()))
S = []
for (sid, st), g in vh[vh.subject_id.isin(set(subj.tolist()))].groupby(['subject_id', 'stay_id'], sort=True):
    g = g.set_index('hr_idx')[C.VITALS]; h0 = int(g.index.min())
    v = g.reindex(range(h0, int(g.index.max()) + 1)).ffill(limit=C.FFILL_LIMIT).to_numpy(np.float64); n = len(v)
    mon = ~np.isnan(v[:, 1:]).any(1); sev = gina_severe(v) & mon
    R = np.where(~mon, -1, np.where(sev, 2, np.where(gina_warning_tier(v) & mon, 1, 0)))
    full = ~np.isnan(v).any(1)
    inp = np.array([t >= C.INPUT_H - 1 and full[t - C.INPUT_H + 1:t + 1].all() for t in range(n)])
    q = np.array([prob.get((st, h0 + t), np.nan) for t in range(n)])
    M = np.where(np.isnan(q), -1, np.where(q >= 0.47, 2, np.where(q >= 0.30, 1, 0)))
    gate = np.full(n, 'closed: < 12 complete hours', dtype=object)
    gate[~mon] = 'not monitored'; gate[inp & mon] = 'open: no stored output (horizon incomplete)'
    gate[[(st, h0 + t) in flagged for t in range(n)]] = 'open: in-episode (rule urgent)'; gate[~np.isnan(q)] = 'open: model output'
    ons = np.where(mon[:-2] & ~sev[:-2] & sev[1:-1] & sev[2:])[0] + 1 if n > 2 else np.array([], int)
    S.append(dict(R=R, M=M, sev=sev, mon=mon, ons=ons, gate=gate))


def replay(S, system, level):
    """Episode detection (6 h look-back, strictly pre-onset), on-onset detection and alarm runs on the hourly timeline."""
    n_on = det = on_det = det_ns = sev_lb = 0; leads = []; det_gate = {}; n_gate = {}
    runs = {'precede an onset': 0, 'during a severe state': 0, 'false': 0}
    hours = 0
    for s in S:
        L = {'Rule': s['R'], 'Model': s['M'], 'Fused': np.maximum(s['R'], s['M'])}[system]
        a = (L >= level) & s['mon']
        hours += s['mon'].sum()
        for oh in s['ons']:
            n_on += 1
            gk = s['gate'][oh - 1]; n_gate[gk] = n_gate.get(gk, 0) + 1
            on_det += a[oh]
            lb = range(max(0, oh - LB), oh)
            sev_lb += s['sev'][list(lb)].any()
            det_ns += any(a[j] and not s['sev'][j] for j in lb)      # alarm outside any severe hour
            js = [j for j in range(max(0, oh - LB), oh) if a[j]]
            if js:
                det += 1; leads.append(oh - js[0]); det_gate[gk] = det_gate.get(gk, 0) + 1
        k = 0
        while k < len(a):
            if a[k]:
                e = k
                while e + 1 < len(a) and a[e + 1]:
                    e += 1
                if any(1 <= oh - t <= LB for t in range(k, e + 1) for oh in s['ons']):
                    runs['precede an onset'] += 1
                elif s['sev'][k:e + 1].any():
                    runs['during a severe state'] += 1
                else:
                    runs['false'] += 1
                k = e + 1
            else:
                k += 1
    days = hours / 24; Lr = np.array(leads)
    out = {'Monitored hours': int(hours), 'Patient-days': round(days, 1), 'Onsets': n_on,
           'Pre-onset detected': f'{det} ({det / n_on:.3f})',
           'Lead median (IQR)': f'{np.median(Lr):.0f} ({np.percentile(Lr, 25):.0f}-{np.percentile(Lr, 75):.0f})' if len(Lr) else '-',
           'Pre-onset detected, alarm outside severe hours': f'{det_ns} ({det_ns / n_on:.3f})',
           'Onsets with a severe hour in the look-back': sev_lb,
           'Detected at onset hour': f'{on_det} ({on_det / n_on:.3f})',
           'Alarm runs': sum(runs.values()), **{f'Runs: {k}': v for k, v in runs.items()},
           'False alarms/day': round(runs['false'] / days, 2)}
    for gk in sorted(n_gate):
        out[f'Pre-onset detected | hour before onset = {gk}'] = f'{det_gate.get(gk, 0)}/{n_gate[gk]}'
    return out

cfgB = [('Rule, warning or higher', 'Rule', 1), ('Rule, urgent', 'Rule', 2), ('Model, >= 0.30', 'Model', 1),
        ('Model, >= 0.47', 'Model', 2), ('Fused, warning or higher', 'Fused', 1), ('Fused, urgent', 'Fused', 2)]
print(pd.Series(np.concatenate([s['gate'] for s in S])).value_counts().to_string())
print(pd.DataFrame({name: replay(S, sy, lv) for name, sy, lv in cfgB}).fillna('-').to_string())
