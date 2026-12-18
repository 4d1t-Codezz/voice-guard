| Attack | System | In training? | Baseline (LFCC + logistic regression): EER / caught | wav2vec 2.0 features + logistic regression: EER / caught | same, also trained on phone-damaged copies: EER / caught |
|---|---|---|---|---|---|
| A07 | TTS: RNN + WORLD + GAN post-filter | no | 21.2% / 63% | 0.1% / 99% | 0.1% / 100% |
| A08 | TTS: neural source-filter | no | 16.6% / 78% | 0.1% / 100% | 0.1% / 100% |
| A09 | TTS: Vocaine vocoder | no | 4.3% / 98% | 0.4% / 97% | 0.0% / 100% |
| A10 | TTS: Tacotron 2 + WaveRNN | no | 33.5% / 35% | 12.1% / 12% | 15.2% / 8% |
| A11 | TTS: Tacotron 2 + Griffin-Lim | no | 10.8% / 90% | 2.7% / 68% | 5.9% / 35% |
| A12 | TTS: RNN + WaveNet | no | 39.9% / 22% | 8.0% / 33% | 1.3% / 90% |
| A13 | TTS+VC: concatenation + filtering | no | 19.0% / 73% | 0.1% / 100% | 0.0% / 100% |
| A14 | TTS+VC: LSTM + STRAIGHT | no | 22.6% / 56% | 1.7% / 84% | 0.1% / 100% |
| A15 | TTS+VC: LSTM + WaveNet | no | 19.4% / 65% | 15.2% / 5% | 0.8% / 92% |
| A16 | TTS: concatenation (same as training A04) | same system | 22.9% / 58% | 0.2% / 99% | 0.5% / 98% |
| A17 | VC: VAE + waveform filtering | no | 31.0% / 34% | 0.6% / 95% | 0.1% / 100% |
| A18 | VC: i-vector + MFCC vocoder | no | 28.5% / 37% | 0.0% / 100% | 0.2% / 98% |
| A19 | VC: spectral filtering (same as training A06) | same system | 17.8% / 68% | 0.0% / 100% | 0.3% / 98% |