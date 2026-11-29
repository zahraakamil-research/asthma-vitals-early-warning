"""Step 11 (revision) - cohort coding and timing of the qualifying information, carried-forward outcomes, and
sensitivity analyses with the frozen Conformer (measured targets, input gap, invasive ventilation, code subset).
Reviewer 1, comment 7. Needs BigQuery (diagnoses and the MIMIC-IV derived ventilation table)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from google.colab import auth
from google.cloud import bigquery

import config as C
from src import data_eicu as DE
from src import evaluate as E
from src.gina_rule import gina_severe, gina_warning_tier
auth.authenticate_user(); bq = bigquery.Client(project=C.GCP_PROJECT)
pd.set_option('display.width', 250)

d = dict(np.load(f'{C.MIMIC_DIR}/windows_12h_2h_gina2026.npz', allow_pickle=True))
vh = pd.read_parquet(f'{C.MIMIC_DIR}/vitals_hourly.parquet')
p = np.load(f'{C.OUT_DIR}/conformer/test_probs.npy')
te = np.where(d['split'] == 'test')[0]
X, flag, y, subj, stay, end = (d[k][te] for k in ['X', 'flag', 'y', 'subject', 'stay', 'end'])
prob = np.full(len(te), np.nan); prob[flag == 0] = p

# ---------- 1. cohort definition: which codes qualify each stay, and timing ----------
A = f"""SELECT i.stay_id, d.icd_version, d.icd_code, d.seq_num FROM `{C.MIMIC_ICU}.icustays` i
        JOIN `{C.MIMIC_HOSP}.diagnoses_icd` d USING (subject_id, hadm_id)
        WHERE (d.icd_version = 9 AND d.icd_code LIKE '493%') OR (d.icd_version = 10 AND d.icd_code LIKE 'J45%')"""
codes = bq.query(A).to_dataframe()
codes = codes[codes.stay_id.isin(set(d['stay'].tolist()))]
codes['grp'] = np.where(codes.icd_version == 10, 'ICD-10 J45', np.where(codes.icd_code.str.startswith('4932'),
                        'ICD-9 493.2 (chronic obstructive asthma)', 'ICD-9 493 other'))
by_stay = codes.groupby('stay_id').grp.agg(lambda s: ' + '.join(sorted(set(s))))
print('MIMIC-IV stays with >=1 window by qualifying code group (codes are hospital-admission billing codes, assigned at discharge):')
print(by_stay.value_counts().to_string())
print('stays whose asthma code is the first-listed diagnosis:', int(codes[codes.seq_num == 1].stay_id.nunique()), 'of', by_stay.size)
copd_only = set(by_stay[by_stay == 'ICD-9 493.2 (chronic obstructive asthma)'].index)

pt, ast, adult = DE.cohort()
e = DE.build_windows(DE.hourly(adult), adult)
st109 = np.unique(e['stay'][e['flag'] == 0])
dx = pd.read_csv(f'{C.EICU_RAW}/diagnosis.csv.gz'); ph = pd.read_csv(f'{C.EICU_RAW}/pastHistory.csv.gz')
m_dx = dx.diagnosisstring.str.contains('asthma', case=False, na=False) | dx.icd9code.astype(str).str.contains(r'\b493|J45', na=False)
m_ph = ph.pasthistorypath.str.contains('asthma', case=False, na=False)
first_dx = dx[m_dx].groupby('patientunitstayid').diagnosisoffset.min()
first_ph = ph[m_ph].groupby('patientunitstayid').pasthistoryenteredoffset.min()
first_pred = pd.Series({s: (e['end'][e['stay'] == s].min() + 1) * 60 for s in st109})   # minutes from unit admission
rows = []
for s in st109:
    t = min(first_dx.get(s, np.inf), first_ph.get(s, np.inf))
    rows.append({'source': ('diagnosis' if s in first_dx else '') + (' + past history' if s in first_ph else ''),
                 'available by first prediction': t <= first_pred[s]})
r = pd.DataFrame(rows)
print('\neICU 109 stays by qualifying source:'); print(r.source.str.strip(' +').value_counts().to_string())
print('eICU stays whose qualifying entry was recorded by the first prediction time:', int(r['available by first prediction'].sum()), 'of', len(r))

# ---------- 2. carried-forward values in the target and inputs ----------
raw_av, depth = {}, {}
for (sid, s), g in vh[vh.subject_id.isin(set(subj.tolist()))].groupby(['subject_id', 'stay_id'], sort=True):
    g = g.set_index('hr_idx')[C.VITALS]; h0 = int(g.index.min())
    v = g.reindex(range(h0, int(g.index.max()) + 1)).to_numpy(np.float64)
    dep = np.zeros_like(v)                                 # hours since the last measured value, per channel
    dep[0] = np.where(np.isnan(v[0]), 99, 0)
    for k in range(1, len(v)):
        dep[k] = np.where(np.isnan(v[k]), dep[k - 1] + 1, 0)
    raw_av[s], depth[s] = (h0, v), dep
meas_h = np.zeros(len(te), bool); y_meas = np.zeros(len(te), bool); dmax_all = np.zeros(len(te))
for i in range(len(te)):
    h0, v = raw_av[stay[i]]; dep = depth[stay[i]]; k = end[i] - h0
    hor = v[k + 1:k + 3]
    meas_h[i] = ~np.isnan(hor[:, 1:]).any()                # RR and SpO2 measured in both horizon hours
    y_meas[i] = gina_severe(np.where(np.isnan(hor), [80.0, 15.0, 97.0], hor)).all()   # missing value -> not severe
    dmax_all[i] = dep[k - 11:k + 3].max()
ev = flag == 0
pos = ev & (y == 1)
print(f'\nEvaluated positives (test): {pos.sum()} | positive only because of carried-forward values '
      f'(not severe in both hours on measured values): {(pos & ~y_meas).sum()} | positives with a carried-forward target hour: {(pos & ~meas_h).sum()}')
print(f'Evaluated windows with a carried-forward target hour: {(ev & ~meas_h).sum()} of {ev.sum()}')

# ---------- 3. invasive ventilation hours (MIMIC-IV derived table) ----------
vent = None
for ds in ['mimiciv_3_1_derived', 'mimiciv_derived']:
    try:
        vent = bq.query(f"""SELECT v.stay_id, TIMESTAMP_DIFF(v.starttime, i.intime, HOUR) AS h1, TIMESTAMP_DIFF(v.endtime, i.intime, HOUR) AS h2
            FROM `physionet-data.{ds}.ventilation` v JOIN `{C.MIMIC_ICU}.icustays` i USING (stay_id)
            WHERE v.ventilation_status IN ('InvasiveVent', 'Tracheostomy')""").to_dataframe()
        print('ventilation table:', ds); break
    except Exception as ex:
        print('not available:', ds, str(ex)[:80])
vent_win = np.zeros(len(te), bool)
if vent is not None:
    vs = vent[vent.stay_id.isin(set(stay.tolist()))]
    hrs = {}
    for s_, a_, b_ in vs.itertuples(index=False):
        hrs.setdefault(s_, set()).update(range(int(a_), int(b_) + 1))
    vent_win = np.array([any(h in hrs.get(s_, ()) for h in range(e_ - 11, e_ + 3)) for s_, e_ in zip(stay, end)])
    print(f'test stays with invasive ventilation: {len(set(vs.stay_id) & set(stay.tolist()))} | windows touching it: {vent_win.sum()} of {len(te)}')

# ---------- 4. sensitivity analyses with the frozen predictions ----------
rw_all = np.zeros(len(te), bool); rw_all[ev] = gina_warning_tier(X[ev][:, -1])


def evaluate(keep, name):
    k = np.where(keep)[0]
    Xk, fk, yk, sk = X[k], flag[k], y[k], stay[k]
    seg, on = E.timeline(Xk, sk, fk, yk)
    pk = prob[k][fk == 0]; yv = yk[fk == 0]
    row = {'Analysis': name, 'Evaluated windows': int((fk == 0).sum()), 'Onsets': int(yv.sum()),
           'AUC': round(roc_auc_score(yv, pk), 3)}
    for lab, a in [('0.30', pk >= 0.30), ('0.47', pk >= 0.47), ('fused >= warning', rw_all[k][fk == 0] | (pk >= 0.30))]:
        m = E.event_metrics(a, fk, seg, on)
        row[f'Recall {lab}'] = round(m['event_recall'], 3); row[f'Alarm prec {lab}'] = round(m['alarm_precision'], 3)
        row[f'FA/day {lab}'] = round(m['false_alarms_per_day'], 2)
    return row


allw = np.ones(len(te), bool)
res = [evaluate(allw, 'Published (input gap <= 2 h, carried-forward target allowed)'),
       evaluate(meas_h | ~ev, 'Measured target: RR and SpO2 measured in both horizon hours'),
       evaluate((dmax_all <= 1), 'Input and target gap <= 1 h'),
       evaluate((dmax_all <= 0), 'No carried-forward value (gap 0 h)')]
if vent is not None:
    res.append(evaluate(~vent_win, 'Excluding windows touching invasive ventilation'))
res.append(evaluate(~np.isin(stay, list(copd_only)), 'Excluding stays coded only ICD-9 493.2'))
R = pd.DataFrame(res).set_index('Analysis').T
print('\nSensitivity analyses (MIMIC-IV test set, frozen Conformer and thresholds)'); print(R.to_string())
