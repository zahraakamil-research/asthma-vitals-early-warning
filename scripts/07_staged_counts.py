"""Step 7 (revision) - staged accounting of patients, stays, windows and episode onsets (Table 2, Section 3.4),
patient-level age, and the eICU column of Table 2. Reviewer 1, comments 1 and 4."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

import config as C
from src import data_eicu as DE
from src.data_mimic import stay_windows
from src.gina_rule import gina_severe

d = dict(np.load(f'{C.MIMIC_DIR}/windows_12h_2h_gina2026.npz', allow_pickle=True))
vh = pd.read_parquet(f'{C.MIMIC_DIR}/vitals_hourly.parquet')

# unique onsets in the hourly series (non-severe hour followed by two severe hours), with or without 12 h of history
on_rows = []
for (sid, stay), g in vh.groupby(['subject_id', 'stay_id'], sort=True):
    g = g.set_index('hr_idx')[C.VITALS]
    v = g.reindex(range(g.index.min(), g.index.max() + 1)).ffill(limit=C.FFILL_LIMIT).to_numpy(np.float64)
    ok = ~np.isnan(v[:, 1:]).any(1); s = gina_severe(v) & ok
    on_rows += [(sid, stay) for _ in np.where(ok[:-2] & ~s[:-2] & s[1:-1] & s[2:])[0]]
onsets = pd.DataFrame(on_rows, columns=['subject', 'stay'])
onsets['split'] = onsets.subject.map(dict(zip(d['subject'], d['split'])))

rows = []
for s in ['train', 'val', 'test', 'all']:
    m = np.ones(len(d['y']), bool) if s == 'all' else d['split'] == s
    ev = m & (d['flag'] == 0); stays = len(np.unique(d['stay'][m]))
    _, first = np.unique(d['subject'][m], return_index=True); age = d['age'][m][first]
    rows.append({'Set': s, 'Patients': len(first), 'Stays with >=1 window': stays,
                 'Age per patient, median (IQR)': f'{np.median(age):.0f} ({np.percentile(age, 25):.0f}-{np.percentile(age, 75):.0f})',
                 'All complete windows': int(m.sum()), 'In-episode windows': int((m & (d['flag'] == 1)).sum()),
                 'Evaluated windows': int(ev.sum()), 'Positive windows = onsets with 12 h history': int((ev & (d['y'] == 1)).sum()),
                 'Ambiguous windows': int((ev & (d['transient'] == 1)).sum()),
                 'Training windows used': int((ev & (d['transient'] == 0)).sum()) if s == 'train' else None,
                 'All onsets in hourly series': int(len(onsets) if s == 'all' else (onsets.split == s).sum()),
                 'Evaluated windows per stay': round(ev.sum() / stays, 1)})
print(pd.DataFrame(rows).set_index('Set').T.to_string())

# eICU column (same definitions)
pt, ast, adult = DE.cohort()
vhe = DE.hourly(adult).rename(columns={'hour': 'hr_idx'})
n = {'all': 0, 'flag': 0, 'eval': 0, 'amb': 0, 'pos': 0}; st_any, st_ev = set(), set()
for sid, g in vhe.groupby('patientunitstayid', sort=False):
    r = stay_windows(g, DE.COLS)
    if r is None:
        continue
    inp, hor, _ = r; a, fl = gina_severe(hor), gina_severe(inp)[:, -1]
    n['all'] += len(inp); n['flag'] += fl.sum(); n['eval'] += (~fl).sum()
    n['amb'] += (~fl & a.any(1) & ~a.all(1)).sum(); n['pos'] += (~fl & a.all(1)).sum()
    st_any.add(sid); st_ev.update([sid] if (~fl).any() else [])
t = pt[pt.patientunitstayid.isin(st_ev)]; pats = t.drop_duplicates('uniquepid'); los = t.unitdischargeoffset / 1440
print(f"eICU | stays with >=1 window {len(st_any)} | with an evaluated window {len(st_ev)} | patients {t.uniquepid.nunique()} | "
      f"windows {n['all']} | in-episode {n['flag']} | evaluated {n['eval']} | ambiguous {n['amb']} | onsets {n['pos']}")
print(f"eICU characteristics (109 stays) | age {np.median(pats.age_n):.0f} ({np.percentile(pats.age_n, 25):.0f}-{np.percentile(pats.age_n, 75):.0f}) | "
      f"female {(pats.gender == 'Female').mean() * 100:.1f}% | ICU LOS {los.median():.1f} ({los.quantile(.25):.1f}-{los.quantile(.75):.1f}) d | "
      f"in-hospital mortality {(t.hospitaldischargestatus == 'Expired').mean() * 100:.1f}%")
