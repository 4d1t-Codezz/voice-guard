### Baseline (LFCC + logistic regression)

Features: `lfcc`; regularisation 0.0001; trained on asv19_train__clean; tuning-set EER 15.19%.

| Test | Clips | Equal error rate (95% range) | Accuracy | Fakes caught | Real voices wrongly flagged | Calibration error |
|---|---|---|---|---|---|---|
| asv19_eval | 24,000 (2,431 real) | 23.3% (22.3% to 24.2%) | 62.6% | 59.6% | 11.3% | 0.17 |
| itw | 6,000 (3,000 real) | 59.7% (58.4% to 60.8%) | 37.2% | 57.0% | 82.6% | 0.48 |
| asv5 | 12,159 (2,583 real) | 36.8% (35.6% to 37.9%) | 74.9% | 85.9% | 65.9% | 0.16 |
| asv19_eval_sub:clean | 4,600 (2,000 real) | 22.5% (21.5% to 23.6%) | 72.4% | 59.3% | 10.7% | 0.10 |
| asv19_eval_sub:landline | 4,600 (2,000 real) | 37.0% (35.7% to 38.3%) | 52.0% | 16.9% | 2.2% | 0.35 |
| asv19_eval_sub:mobile | 4,600 (2,000 real) | 36.2% (34.7% to 37.5%) | 53.4% | 19.8% | 2.9% | 0.32 |
| asv19_eval_sub:mobile_noisy | 4,600 (2,000 real) | 42.8% (41.6% to 44.1%) | 49.5% | 15.5% | 6.3% | 0.28 |
| itw_sub:clean | 2,000 (1,000 real) | 60.5% (58.2% to 62.4%) | 37.1% | 56.4% | 82.2% | 0.48 |
| itw_sub:landline | 2,000 (1,000 real) | 56.5% (54.6% to 58.6%) | 49.9% | 16.6% | 16.8% | 0.37 |
| itw_sub:mobile | 2,000 (1,000 real) | 53.7% (51.4% to 56.0%) | 52.0% | 19.3% | 15.2% | 0.34 |
| itw_sub:mobile_noisy | 2,000 (1,000 real) | 48.1% (45.6% to 49.9%) | 53.3% | 19.3% | 12.7% | 0.28 |

### wav2vec 2.0 features + logistic regression

Features: `[2, 3, 4]`; regularisation 0.0001; trained on asv19_train__clean; tuning-set EER 0.00%.

| Test | Clips | Equal error rate (95% range) | Accuracy | Fakes caught | Real voices wrongly flagged | Calibration error |
|---|---|---|---|---|---|---|
| asv19_eval | 24,000 (2,431 real) | 5.6% (5.1% to 6.0%) | 78.7% | 76.3% | 0.0% | 0.21 |
| itw | 6,000 (3,000 real) | 41.8% (40.6% to 43.0%) | 50.8% | 99.9% | 98.2% | 0.49 |
| asv5 | 12,159 (2,583 real) | 26.7% (25.8% to 27.6%) | 81.9% | 97.6% | 76.3% | 0.18 |
| asv19_eval_sub:clean | 4,600 (2,000 real) | 5.2% (4.5% to 5.8%) | 86.7% | 76.5% | 0.0% | 0.13 |
| asv19_eval_sub:landline | 4,600 (2,000 real) | 19.3% (18.2% to 20.3%) | 60.5% | 99.6% | 90.3% | 0.39 |
| asv19_eval_sub:mobile | 4,600 (2,000 real) | 25.2% (23.9% to 26.4%) | 57.2% | 100.0% | 98.4% | 0.43 |
| asv19_eval_sub:mobile_noisy | 4,600 (2,000 real) | 37.6% (36.3% to 38.9%) | 56.9% | 99.0% | 97.8% | 0.43 |
| itw_sub:clean | 2,000 (1,000 real) | 41.6% (39.5% to 44.0%) | 50.9% | 99.9% | 98.1% | 0.49 |
| itw_sub:landline | 2,000 (1,000 real) | 22.3% (20.4% to 24.3%) | 69.3% | 93.5% | 54.8% | 0.30 |
| itw_sub:mobile | 2,000 (1,000 real) | 26.5% (24.6% to 28.6%) | 59.5% | 96.2% | 77.3% | 0.40 |
| itw_sub:mobile_noisy | 2,000 (1,000 real) | 27.9% (26.4% to 30.0%) | 57.0% | 98.5% | 84.6% | 0.43 |

### same, also trained on phone-damaged copies

Features: `7`; regularisation 0.01; trained on asv19_train__clean, asv19_train__aug; tuning-set EER 1.35%.

| Test | Clips | Equal error rate (95% range) | Accuracy | Fakes caught | Real voices wrongly flagged | Calibration error |
|---|---|---|---|---|---|---|
| asv19_eval | 24,000 (2,431 real) | 4.0% (3.6% to 4.3%) | 87.2% | 85.8% | 0.0% | 0.09 |
| itw | 6,000 (3,000 real) | 10.1% (9.3% to 10.8%) | 89.0% | 85.0% | 6.9% | 0.03 |
| asv5 | 12,159 (2,583 real) | 9.6% (8.9% to 10.3%) | 94.6% | 97.9% | 17.6% | 0.03 |
| asv19_eval_sub:clean | 4,600 (2,000 real) | 3.7% (3.0% to 4.2%) | 92.2% | 86.2% | 0.1% | 0.06 |
| asv19_eval_sub:landline | 4,600 (2,000 real) | 7.2% (6.5% to 7.8%) | 85.6% | 74.5% | 0.0% | 0.10 |
| asv19_eval_sub:mobile | 4,600 (2,000 real) | 6.8% (6.0% to 7.5%) | 80.6% | 65.7% | 0.0% | 0.13 |
| asv19_eval_sub:mobile_noisy | 4,600 (2,000 real) | 9.9% (8.9% to 10.8%) | 70.3% | 47.5% | 0.0% | 0.22 |
| itw_sub:clean | 2,000 (1,000 real) | 10.2% (8.8% to 11.5%) | 88.8% | 85.5% | 7.8% | 0.04 |
| itw_sub:landline | 2,000 (1,000 real) | 9.4% (8.2% to 10.8%) | 82.6% | 67.3% | 2.1% | 0.08 |
| itw_sub:mobile | 2,000 (1,000 real) | 11.8% (10.4% to 13.4%) | 76.9% | 55.0% | 1.2% | 0.14 |
| itw_sub:mobile_noisy | 2,000 (1,000 real) | 16.0% (14.6% to 17.9%) | 70.2% | 42.4% | 2.1% | 0.20 |

### wav2vec 2.0, silence NOT trimmed

Features: `[2, 3, 4]`; regularisation 0.0001; trained on asv19_train__clean__notrim; tuning-set EER 0.00%.

| Test | Clips | Equal error rate (95% range) | Accuracy | Fakes caught | Real voices wrongly flagged | Calibration error |
|---|---|---|---|---|---|---|
| asv19_eval | 24,000 (2,431 real) | 0.4% (0.3% to 0.5%) | 93.4% | 92.6% | 0.0% | 0.05 |
| itw | 6,000 (3,000 real) | 41.5% (40.2% to 42.6%) | 50.3% | 100.0% | 99.4% | 0.50 |
