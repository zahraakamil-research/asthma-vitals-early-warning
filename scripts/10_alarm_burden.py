"""Step 10 (revision) - alarm burden of the instantaneous rule (Table 8) with an explicit unavailable category, the
same hourly pipeline in both databases (implausible values removed before averaging; hours without SpO2 or RR kept
in the denominator), and the effect of holding an active alert across unavailable hours. Reviewer 1, comment 5."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

import config as C
from src import data_eicu as DE


def burden(t, stay, spo2, rr, age):
    """Rule level per recorded hour (rows = hours with at least one vital-sign record, as in the paper).
    Unavailable = SpO2 or RR missing or outside the plausible range. Alarms counted (a) as published: an unavailable
    hour ends an active alert, so a later abnormal hour is a new alarm; (b) holding the last valid level across
    unavailable hours."""
    t = t.sort_values([stay, 'h']).copy()
    una = ~t[rr].between(1, 80) | ~t[spo2].between(50, 100)
    rr_lim = np.where(t[age] <= 5, 40, 30)
    lvl = np.select([una, (t[spo2] < 92) | (t[rr] > rr_lim), t[spo2] < 94], [-1, 2, 1], 0)
    t['lvl'] = lvl
    prev = t.groupby(stay).lvl.shift(1).fillna(0)
    held = t.lvl.where(t.lvl >= 0).groupby(t[stay]).ffill().fillna(0)
    prev_held = held.groupby(t[stay]).shift(1).fillna(0)
    days = len(t) / 24
    out = {'Stays': t[stay].nunique(), 'Recorded hours': len(t), 'Patient-days': round(days, 1)}
    for k, n in [(0, 'Normal'), (1, 'Warning'), (2, 'Urgent'), (-1, 'Unavailable')]:
        out[f'{n} % hours'] = round((t.lvl == k).mean() * 100, 2)
    for L, n in [(1, 'Warning-or-higher'), (2, 'Urgent')]:
        a = ((t.lvl >= L) & (prev < L)).sum()
        b = ((held >= L) & (prev_held < L) & (t.lvl >= 0)).sum()
        out[f'{n} new alarms/day (a) published'] = round(a / days, 2)
        out[f'{n} new alarms/day (b) held'] = round(b / days, 2)
        out[f'{n}: alarms re-opened after unavailable hours'] = int(a - b)
    # active alerts that met an unavailable hour
    out['Unavailable hours during an active warning-or-higher alert'] = int(((t.lvl == -1) & (prev >= 1)).sum())
    return out


d = np.load(f'{C.MIMIC_DIR}/windows_12h_2h_gina2026.npz', allow_pickle=True)
vh = pd.read_parquet(f'{C.MIMIC_DIR}/vitals_hourly.parquet')
tm = vh[vh.subject_id.isin(set(np.unique(d['subject'][d['split'] == 'test']).tolist()))].rename(columns={'hr_idx': 'h'})
pt, ast, adult = DE.cohort()
age = pt.set_index('patientunitstayid').age_n
te_ = DE.hourly(ast).rename(columns={'hour': 'h'}); te_['age'] = te_.patientunitstayid.map(age)
pd.set_option('display.width', 250)
print(pd.DataFrame({'MIMIC-IV (test)': burden(tm, 'stay_id', 'spo2', 'resp_rate', 'anchor_age'),
                    'eICU (all asthma stays)': burden(te_, 'patientunitstayid', 'sao2', 'respiration', 'age')}).to_string())
