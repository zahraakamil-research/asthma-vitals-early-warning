# Early warning of severe asthma deterioration from vital signs

Research Code Repository

Authors: Z. K. Sadoon and H. H. Jabbar

Year: 2026

This repository provides the source code and implementation details for the research study.

The project presents a hybrid early-warning framework combining instantaneous clinical rule-based assessment with deep learning-based prediction to identify the risk of severe asthma deterioration using vital signs.

The repository is intended to support research transparency, reproducibility, and independent evaluation of the proposed methodology.

The approach has two parallel branches whose decisions are fused by reporting the more severe one:

1. **Instantaneous GINA 2026 rule.** It is applied to every reading, at all ages. The result is urgent if SpO2 < 92 % or RR > 30 /min (RR > 40 /min at age ≤ 5), and warning if SpO2 is 92–93 %.
2. **Conformer early warning.** It is used for adults with 12 h of hourly HR, RR and SpO2 plus age. It estimates the risk that a sustained GINA 2026 severe episode starts within the next 2 h. The warning threshold is 0.30 and the urgent threshold is 0.47; both were selected on validation data.

## Data are not included

This repository contains **code only**. Both databases are available from PhysioNet under their own terms:

- **MIMIC-IV v3.1** (development and internal test): https://physionet.org/content/mimiciv/3.1/. Access requires a credentialed PhysioNet account, completion of the required human-subjects training and a signed data use agreement. The study queried it through Google BigQuery.
- **eICU-CRD Demo v2.0.1** (external test): https://physionet.org/content/eicu-crd-demo/2.0.1/.

The following are derived from patient records and are therefore **not** published here:

- patient identifiers and split lists;
- window files;
- model weights;
- per-window probabilities.

Credentialed PhysioNet users may request them from the corresponding author.

## Repository layout

```
config.py                         paths, thresholds, seeds and training settings
src/gina_rule.py                  instantaneous rule, episode criterion, alarm burden
src/data_mimic.py                 BigQuery cohort and hourly vitals, 12 h windows, labels, patient split
src/data_eicu.py                  eICU-CRD Demo cohort and windows with the same build setting
src/models.py                     Conformer, 1D ResNet, PatchTST (all take x: B x 12 x 3 and age)
src/train.py                      two-stage training, checkpoint ensemble, CatBoost
src/evaluate.py                   thresholds, hour/episode metrics, bootstrap CIs, Wilson CI, calibration
src/explain.py                    Integrated Gradients
scripts/00_verify_against_original.py   checks that the data preparation rebuilds the study dataset
scripts/01_build_mimic_dataset.py       Sections 3.2-3.4
scripts/02_train_models.py              Sections 3.5-3.6
scripts/03_evaluate_internal.py         Tables 3-7, Section 4.6
scripts/04_external_eicu.py             Section 4.9, Table 9, eICU part of Table 8
scripts/05_rule_latency_cohort.py       Table 2, Fig. 2 counts, Table 8, Section 4.10
scripts/06_explain_and_figures.py       Section 4.7, Figs. 3-5
scripts/07_staged_counts.py             Table 2 staged counts, patient-level age, eICU column
scripts/08_timing_fusion_workflow.py    alarm timing, fusion level mapping (Table 6), full-workflow replay
scripts/09_external_counts.py           Table 9 from unrounded counts (contingency and alarm counts)
scripts/10_alarm_burden.py              Table 8 with the unavailable category and held-alert analysis
scripts/11_sensitivity.py               cohort coding, carried-forward outcomes, sensitivity analyses
scripts/12_seed_and_ensemble.py         seed sensitivity (Conformer, CatBoost) and ensemble vs base model
scripts/13_simple_comparators.py        logistic (last value, trend, distance) and NEWS2-style comparators
tests/test_synthetic_timeline.py        synthetic timeline with expected results (no restricted data)
requirements-lock.txt                   package versions of the Colab runtime
```

## From cohort extraction to each table

| Paper item | Script | Main functions |
|---|---|---|
| Cohort query, hourly binning, plausibility filter | 01 | `data_mimic.HOURLY_SQL`, `query_hourly` |
| Windows, labels, exclusions, forward fill | 01 | `data_mimic.stay_windows`, `build_windows` |
| Patient split | 01 | `data_mimic.split_patients` (seed 42) |
| Fig. 2, Table 2 | 05, 07 | staged counts, cohort characteristics |
| Model and baseline settings, training, checkpoint selection | 02 | `models.py`, `train.train_two_stage` (early stopping on validation AUC), `load_ensemble` (epochs 3-5), `train_catboost` |
| Thresholds, Tables 3-7 | 03, 13 | `evaluate.pick_thresholds`, `event_metrics`, `bootstrap_counts` |
| Calibration (Section 4.6) | 03 | `evaluate.fit_platt` (validation data only), `calibration` |
| Alarm matching (Section 3.10) | 03, 08 | `evaluate.timeline`, `_segment_events`, `event_metrics` |
| Table 8 | 04, 05, 10 | `gina_rule.alarm_burden` |
| Table 9, Section 4.9 | 04, 09 | frozen ensemble on eICU, patient-level bootstrap |
| Section 4.7, Figs. 3-5 | 06 | `explain.attribution`, `overall_share`, `per_window_share` |
| Sensitivity and seed analyses | 11, 12 | measured targets, input gap, ventilation, ICD-9 493.2, seeds |

**Time binning and imputation are causal.** `hr_idx` is the whole number of hours since ICU admission (BigQuery `TIMESTAMP_DIFF(charttime, intime, HOUR)`). The aggregate of hour h therefore covers [h, h + 1) and is available at the end of that hour. Gaps are filled only with the last earlier value, for at most two hours. A window ending at hour e is scored at the end of hour e. It uses hours e-11 to e, and its target is hours e+1 and e+2.

## Synthetic check

`python tests/test_synthetic_timeline.py` builds two artificial stays. It checks the expected window end times, labels, gap handling, onset positions, alarm runs, lead times and false alarms, and it needs no PhysioNet data.

## How to run (Google Colab)

```python
!git clone https://github.com/zahraakamil-research/asthma-vitals-early-warning
%cd asthma-vitals-early-warning
!pip -q install catboost
from google.colab import drive; drive.mount('/content/drive')
```

Then:

1. Set `GCP_PROJECT` in `config.py` to the Google Cloud project linked to your PhysioNet account.
2. Run the scripts in order:

```python
from google.colab import auth; auth.authenticate_user()   # BigQuery sign-in must run inside the notebook
%run scripts/01_build_mimic_dataset.py
%run scripts/02_train_models.py
%run scripts/03_evaluate_internal.py
%run scripts/04_external_eicu.py
%run scripts/05_rule_latency_cohort.py
%run scripts/06_explain_and_figures.py
# revision analyses
%run scripts/07_staged_counts.py
%run scripts/08_timing_fusion_workflow.py
%run scripts/09_external_counts.py
%run scripts/10_alarm_burden.py
%run scripts/11_sensitivity.py
%run scripts/12_seed_and_ensemble.py
%run scripts/13_simple_comparators.py
```

All derived files are written to `config.WORK` on your own Google Drive.

## Main settings

| Item | Value |
|---|---|
| Cohort | adult ICU stays with ICD-9 493 or ICD-10 J45 (MIMIC-IV v3.1) |
| Signals | HR (220045), RR (220210), SpO2 (220277); plausible ranges 20–250, 1–80, 50–100 |
| Windows | hourly means, forward-fill ≤ 2 h, 12 h input, 2 h horizon |
| Episode label | GINA 2026 severe criterion (SpO2 < 92 % or RR > 30 /min) in both horizon hours |
| Exclusions | windows already meeting the criterion in the last input hour; one-hour (transient) windows removed from training only |
| Standardisation | fixed constants in `config.NORM_STATS` (mean and SD per channel and for age), identical to those of the trained model |
| Split | by patient (`subject_id`), 70 / 15 / 15, seed 42; drawn once over the 5,537 patients with at least one 6 h window at an earlier development stage and kept fixed (`split_patients`) |
| Training | weighted BCE (pos_weight 47.8), Adam 1e-3, batch 512, ≤ 100 epochs, early stopping (patience 10) on validation AUC; then focal loss (α 0.8, γ 2), Adam 1e-4, 10 epochs; ensemble of fine-tuning epochs 3–5 |
| Thresholds | warning = max F1 with recall ≥ 0.80; urgent = lowest threshold with accuracy ≥ 0.95 (validation only) |
| Episode evaluation | 6 h look-back; an alarm is a run of consecutive alarm hours |
| Uncertainty | patient-level bootstrap with 2,000 resamples, also in eICU (stays linked by `uniquepid`); Wilson intervals reported for comparison |

## Environment

Package versions of the Colab runtime are listed in `requirements-lock.txt`. The study used Python 3.13, PyTorch 2.14, torchaudio 2.11, scikit-learn 1.6, NumPy 2.4, pandas 2.2 and CatBoost, on Google Colab with an NVIDIA L4 GPU. GPU training is not bit-for-bit deterministic, so retrained models may differ slightly in the last decimal places.

## Reproducibility note

The study was carried out interactively in Colab notebooks. This repository reorganises the cells that produced the reported results into scripts, without changing the methods.

`scripts/00_verify_against_original.py` rebuilds the dataset in memory and compares it with the original study files. Checked on 15 Nov 2026, the rebuilt dataset was identical to the one used in the paper in:

- windows (522,638) and patients (5,334);
- episode, transient and in-episode labels;
- input values (same total);
- patient split;
- age.

The standardisation constants were computed once at an early development stage. They are published in `config.py` exactly as used by the model.

## Versions

- Earlier commits: code as first submitted.
- v1.1.0: revision. Adds scripts 07-13, the synthetic test and the lockfile. It also corrects patient-level age in Table 2, the eICU alarm-burden pipeline in Table 8 and the fusion row labels.

## License

MIT License. See `LICENSE`.

## Contact

Zahraa Kamil Sadoon, Department of Computer Science, University of Sumer, Iraq. Contact through the corresponding-author address given in the paper.
