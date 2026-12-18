
**asv19_eval_sub**

| Condition | Baseline (LFCC + logistic regression): EER / caught / wrongly flagged | wav2vec 2.0 features + logistic regression: EER / caught / wrongly flagged | same, also trained on phone-damaged copies: EER / caught / wrongly flagged |
|---|---|---|---|
| clean | 22.5% / 59% / 11% | 5.2% / 76% / 0% | 3.7% / 86% / 0% |
| landline | 37.0% / 17% / 2% | 19.3% / 100% / 90% | 7.2% / 75% / 0% |
| mobile | 36.2% / 20% / 3% | 25.2% / 100% / 98% | 6.8% / 66% / 0% |
| mobile_noisy | 42.8% / 16% / 6% | 37.6% / 99% / 98% | 9.9% / 48% / 0% |

**itw_sub**

| Condition | Baseline (LFCC + logistic regression): EER / caught / wrongly flagged | wav2vec 2.0 features + logistic regression: EER / caught / wrongly flagged | same, also trained on phone-damaged copies: EER / caught / wrongly flagged |
|---|---|---|---|
| clean | 60.5% / 56% / 82% | 41.6% / 100% / 98% | 10.2% / 86% / 8% |
| landline | 56.5% / 17% / 17% | 22.3% / 94% / 55% | 9.4% / 67% / 2% |
| mobile | 53.7% / 19% / 15% | 26.5% / 96% / 77% | 11.8% / 55% / 1% |
| mobile_noisy | 48.1% / 19% / 13% | 27.9% / 98% / 85% | 16.0% / 42% / 2% |