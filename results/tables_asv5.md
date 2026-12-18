| Attack | System | n | Baseline (LFCC + logistic regression): EER / caught | wav2vec 2.0 features + logistic regression: EER / caught | same, also trained on phone-damaged copies: EER / caught |
|---|---|---|---|---|---|
| A17 | TTS: ZMM-TTS | 624 | 41.4% / 81% | 43.1% / 83% | 14.0% / 95% |
| A18 | adversarial: A17 + Malafide | 593 | 46.2% / 71% | 31.7% / 99% | 9.5% / 100% |
| A19 | TTS: MaryTTS | 521 | 42.2% / 74% | 29.9% / 99% | 2.7% / 100% |
| A20 | adversarial: A12 + Malafide | 539 | 31.2% / 90% | 18.2% / 100% | 2.4% / 100% |
| A21 | TTS: ToucanTTS + BigVGAN | 622 | 21.5% / 98% | 23.8% / 100% | 4.5% / 100% |
| A22 | TTS: variant of ToucanTTS | 570 | 29.0% / 97% | 23.7% / 100% | 5.4% / 100% |
| A23 | adversarial: ToucanTTS + Malafide | 634 | 20.4% / 99% | 16.4% / 100% | 3.8% / 100% |
| A24 | VC: ASR-based | 581 | 37.2% / 91% | 24.3% / 100% | 9.5% / 100% |
| A25 | VC: DiffVC (diffusion) | 605 | 26.8% / 97% | 14.4% / 100% | 4.6% / 100% |
| A26 | VC: A16 + original noise | 623 | 49.6% / 68% | 35.3% / 98% | 5.4% / 100% |
| A27 | adversarial: A26 + Malacopula | 592 | 42.6% / 78% | 24.2% / 100% | 3.0% / 100% |
| A28 | zero-shot voice cloning: YourTTS | 572 | 39.9% / 83% | 40.8% / 100% | 20.1% / 72% |
| A29 | zero-shot voice cloning: XTTS | 627 | 37.8% / 88% | 39.6% / 85% | 11.2% / 99% |
| A30 | adversarial: A17 + Malafide + Malacopula | 606 | 50.3% / 68% | 32.0% / 99% | 7.6% / 100% |
| A31 | adversarial: A22 + Malacopula | 616 | 33.8% / 93% | 21.9% / 100% | 5.2% / 100% |
| A32 | adversarial: DiffVC + Malacopula | 651 | 32.6% / 95% | 15.5% / 100% | 2.6% / 100% |

| Codec | What it is | n | Baseline (LFCC + logistic regression): EER / caught / wrongly flagged | wav2vec 2.0 features + logistic regression: EER / caught / wrongly flagged | same, also trained on phone-damaged copies: EER / caught / wrongly flagged |
|---|---|---|---|---|---|
| - | no codec | 2496 | 29.9% / 58% / 19% | 14.9% / 89% / 23% | 1.7% / 96% / 0% |
| C01 | Opus, wideband | 909 | 37.4% / 88% / 78% | 23.0% / 100% / 100% | 7.8% / 99% / 21% |
| C02 | AMR, wideband | 919 | 40.8% / 100% / 99% | 25.7% / 100% / 100% | 6.1% / 99% / 16% |
| C03 | Speex, wideband | 862 | 35.4% / 91% / 80% | 25.4% / 100% / 91% | 8.8% / 99% / 25% |
| C04 | Encodec (neural codec) | 863 | 36.9% / 96% / 88% | 26.3% / 100% / 100% | 18.7% / 99% / 65% |
| C05 | MP3 | 915 | 40.7% / 99% / 97% | 18.0% / 100% / 100% | 1.1% / 99% / 2% |
| C06 | M4A (AAC) | 796 | 30.8% / 57% / 17% | 19.0% / 95% / 45% | 2.3% / 98% / 4% |
| C07 | MP3 + Encodec | 905 | 46.3% / 99% / 99% | 30.0% / 100% / 100% | 20.5% / 100% / 60% |
| C08 | Opus, narrowband (phone) | 911 | 33.3% / 89% / 69% | 25.5% / 100% / 100% | 15.9% / 97% / 21% |
| C09 | AMR, narrowband (mobile phone) | 791 | 34.4% / 98% / 94% | 22.2% / 100% / 100% | 5.8% / 97% / 11% |
| C10 | Speex, narrowband (phone) | 911 | 36.6% / 99% / 93% | 30.6% / 100% / 100% | 8.1% / 98% / 27% |
| C11 | played and re-recorded through phones / Bluetooth | 881 | 32.8% / 96% / 85% | 15.4% / 100% / 99% | 2.9% / 96% / 1% |