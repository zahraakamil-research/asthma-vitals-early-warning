"""Synthetic timeline with hand-checked expected results (no restricted data needed).
Checks hour binning conventions, window end times, labels (positive, transient, in-episode), gap handling,
onset positions, alarm runs, lead time and false alarms exactly as used in the paper.
Run:  python tests/test_synthetic_timeline.py   (from the repository root)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

from src import data_mimic as dm
from src import evaluate as E

# hr_idx = whole hours since ICU admission (BigQuery TIMESTAMP_DIFF(charttime, intime, HOUR));
# the aggregate of hour h covers [h, h + 1) and a window ending at hour e is scored at the end of hour e.
rows = []
# Stay A (subject 1): 30 hours, all measured. SpO2 90 % in hours 16-18 (sustained episode, onset hour 16);
# RR 35 /min in hour 24 only (transient).
for h in range(30):
    rows.append((1, 101, 50, h, 80.0, 35.0 if h == 24 else 20.0, 90.0 if 16 <= h <= 18 else 97.0))
# Stay B (subject 2): 31 hours, SpO2 missing in hours 5-7: hours 5-6 are carried forward (limit 2 h), hour 7 stays missing.
for h in range(31):
    rows.append((2, 202, 60, h, 80.0, 20.0, np.nan if 5 <= h <= 7 else 97.0))
vh = pd.DataFrame(rows, columns=['subject_id', 'stay_id', 'anchor_age', 'hr_idx', 'heart_rate', 'resp_rate', 'spo2'])
d = dm.build_windows(vh)

A, B = d['stay'] == 101, d['stay'] == 202
# window ends: stay A from hour 11 (first prediction after 12 complete hours) to 27 (needs hours 28-29 as horizon)
assert d['end'][A].tolist() == list(range(11, 28))
# stay B: any window containing hour 7 is incomplete, so the first window ends at hour 19 (input 8-19)
assert d['end'][B].tolist() == list(range(19, 29))
lab = {e: (y, t, f) for e, y, t, f in zip(d['end'][A], d['y'][A], d['transient'][A], d['flag'][A])}
assert lab[15] == (1, 0, 0)                                  # horizon 16-17 severe, last input hour 15 normal -> positive
assert lab[14] == (0, 1, 0)                                  # horizon 15-16: one severe hour -> transient
assert all(lab[e][2] == 1 for e in (16, 17, 18, 24))         # last input hour severe -> in-episode, excluded
assert lab[22] == (0, 1, 0) and lab[23] == (0, 1, 0)         # isolated RR hour 24 -> transient, never positive
assert d['flag'].sum() == 4 and (d['y'] * (1 - d['flag'])).sum() == 1   # window 16 is also labelled positive but is in-episode
ev = d['flag'] == 0
assert ev.sum() == 23                                        # 13 evaluated windows in A, 10 in B

# alarm matching: alarms at the windows ending at hours 12-13 (one run) and 21 (one run)
seg, onset = E.timeline(d['X'], d['stay'], d['flag'], d['y'])
assert len(np.unique(seg)) == 2
alarm_all = np.isin(d['end'], [12, 13, 21]) & A
m = E.event_metrics(alarm_all[ev], d['flag'], seg, onset)
assert m['episodes'] == 1 and m['detected'] == 1
assert m['lead_median'] == 4                                 # first alarm at hour 12, onset at hour 16
assert np.isclose(m['alarm_precision'], 0.5)                 # 2 runs, 1 followed by an onset within 1-6 h
assert np.isclose(m['false_alarms_per_day'], 1 / (23 / 24))  # 1 false run per 23 evaluated hours

# alarm in the positive window itself -> lead 1 h; alarm at the first window -> lead 5 h (look-back truncated at the
# segment start); alarm after the episode -> not credited and counted as a false alarm
for ends, det, lead, fa in [([15], 1, 1, 0), ([11], 1, 5, 0), ([19], 0, None, 1)]:
    a = np.isin(d['end'], ends) & A
    r = E.event_metrics(a[ev], d['flag'], seg, onset)
    assert r['detected'] == det and (lead is None or r['lead_median'] == lead)
    assert np.isclose(r['false_alarms_per_day'] * 23 / 24, fa)
print('synthetic timeline: all checks passed')
