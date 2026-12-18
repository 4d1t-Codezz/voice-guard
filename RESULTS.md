# Results

Every number here was produced by the code in this repository on 17 December 2026, and every number comes from
`results/*.json` (the tables are written by `python -m experiments.report`). Nothing was typed in by hand.

**Short version.** The model the app uses catches most fakes on clean recordings, including fakes made by systems
it never heard while learning (4.0% equal error rate on ASVspoof 2019, 9.6% on ASVspoof 5, 10.1% on deepfakes of
celebrities posted online). It gets clearly worse on phone-quality audio: on a simulated mobile call it calls only
about half of fakes "AI" (45–59%), and it misses more than half on a noisy line. It is also fooled by some specific
systems (Tacotron 2 + WaveRNN, YourTTS) and gets confused by AI-based audio compression (Encodec).
It has never been tested on real phone calls, real microphone recordings, or the newest commercial cloning
services.

## 1. How it was measured

### Data (details and licences in DATA.md)

| Set | What it is | Clips | Real | Used for |
|---|---|---|---|---|
| ASVspoof 2019 LA train | studio speech, 20 speakers, fakes from 6 systems (A01–A06) | 25,380 | 2,580 | training |
| ASVspoof 2019 LA dev | different 10 speakers, same 6 systems | 10,000 | 1,073 | choosing settings, threshold, calibration |
| ASVspoof 2019 LA eval | different 67 speakers, 13 systems, 11 never used in training | 24,000 | 2,431 | test only |
| ASVspoof 5 eval (slice) | home-microphone speech, 16 newer systems from 2023–24, most clips through a codec | 12,159 | 2,583 | test only |
| In-the-Wild | 58 politicians and celebrities, real clips and deepfakes posted online | 6,000 | 3,000 | test only |

Test sets were scored **once**, at the end, after every choice was fixed. Nothing about the test sets was used to
choose the layer, the regularisation, the threshold or the calibration.

### What the model is

1. Cut silence off the start and end (energy below 40 dB under the peak), keep at most 6 seconds.
2. Run the audio through **wav2vec 2.0 XLS-R 300M** (a speech model from Meta, trained on 436,000 hours of
   unlabeled speech, never on deepfake labels). It is frozen: we never change its weights. It has 25 layers;
   from the chosen layer we take the average over time of its 1,024 numbers.
3. **Logistic regression** (a weighted sum of those 1,024 numbers, then a squash to 0–1) decides real vs fake.
   Real and fake clips are weighted equally during training, because there are 9 fakes for every real clip.
4. **Platt calibration** on the dev set turns the score into a percentage ("chance it's AI").

The **baseline** is the same logistic regression on 120 hand-made sound features (LFCC: the shape of the sound
spectrum on a linear-frequency scale, a standard feature in this field, plus how fast it changes).
I also tried gradient-boosted trees on the LFCC features. They were no better on the held-out-attack check
(28.8% vs 27.5% EER), so the simpler logistic regression stayed as the baseline.

### How settings were chosen (without touching test data)

Candidates: LFCC, each of the 25 wav2vec layers alone, and averages of 3 neighbouring layers; regularisation
1e-4, 1e-3, 1e-2. Each candidate was scored by **leave-attacks-out validation** on ASVspoof 2019 train and dev:
train without attacks {A01, A02}, test on dev clips of A01, A02 and real speech; repeat for {A03, A04} and
{A05, A06}; average the three EERs. This rewards settings that catch *new* fake-making systems, which is the
whole point.

- Clean training: best was the average of layers 2, 3, 4 with regularisation 1e-4 (held-out-attack EER 0.99%).
- Training that also includes phone-damaged copies: best was layer 7 with regularisation 1e-2 (held-out-attack
  EER 8.06%).

The model the app uses ("ssl_phone") is the second one. That choice was made before any test result was seen,
because the app has to work on phone audio. Full selection table: `results/tables_selection.md`.

Note: 1e-4 is the smallest value in the grid, so the true best for the clean model might be even smaller.
I did not extend the grid after seeing results.

### Phone-quality audio

Phone audio was **simulated**, not recorded from real calls. Each test clip was converted with ffmpeg:

| Condition | What was done |
|---|---|
| landline | resample to 8 kHz, telephone band filter 300–3400 Hz, G.711 μ-law codec |
| mobile | 8 kHz, 300–3400 Hz, AMR-NB codec at 12.2 kbit/s (the usual 2G/3G mobile voice codec) |
| mobile_noisy | pink background noise at 15 dB, then AMR-NB at 7.4 kbit/s |

The phone-trained model learned from training clips damaged in *different* ways (white or brown noise at 5–30 dB,
a random band filter, AMR-NB at 4.75/5.9/10.2 kbit/s or the GSM codec), so the test conditions are not copies of
the training conditions. They do share the AMR codec family, so this is a fair but not a fully independent test.
Phone tests used a balanced subset: ASVspoof 2019 eval 4,600 clips (2,000 real, 200 per attack), In-the-Wild
2,000 clips (1,000 real, 1,000 fake).

ASVspoof 5 also contains *real* codec processing done by its organisers (C01–C11), including narrowband phone
codecs and clips played and re-recorded through phones and Bluetooth (C11). Those are reported in section 3.

### The numbers

- **Equal error rate (EER)**: slide the threshold until "fakes missed" equals "real voices flagged"; that shared
  error rate is the EER. 0% is perfect, 50% is a coin flip. It does not depend on where the app puts its threshold,
  so it measures how well the model *separates* real from fake.
- **95% range**: the EER recomputed on 200 resamples of the test clips (bootstrap). It shows how much the number
  would wobble with a different sample of clips of the same size. It does not cover other kinds of audio.
- **Fakes caught / real voices wrongly flagged / accuracy**: at the fixed threshold chosen on dev (calibrated
  chance of AI = 50%). This is what happens with a real, fixed setting on new data.
- **Calibration error (ECE)**: the average gap between "the model said 80%" and "80% of those clips were fakes".
  0 is perfect.

## 2. Main results

| Model | ASVspoof 2019 eval EER | ASVspoof 5 EER | In-the-Wild EER |
|---|---|---|---|
| Baseline: LFCC + logistic regression | 23.3% (22.3–24.2) | 36.8% (35.6–37.9) | 59.7% (58.4–60.8) |
| wav2vec layers 2–4, clean training | 5.6% (5.1–6.0) | 26.7% (25.8–27.6) | 41.8% (40.6–43.0) |
| **wav2vec layer 7, also trained on phone-damaged copies (the app)** | **4.0% (3.6–4.3)** | **9.6% (8.9–10.3)** | **10.1% (9.3–10.8)** |

For the app's model at its fixed threshold:

| Test | Clips (real) | EER (95% range) | Accuracy | Fakes caught | Real voices wrongly flagged | Calibration error |
|---|---|---|---|---|---|---|
| ASVspoof 2019 eval | 24,000 (2,431) | 4.0% (3.6–4.3) | 87.2% | 85.8% | 0.0% (1 of 2,431) | 0.09 |
| ASVspoof 5 | 12,159 (2,583) | 9.6% (8.9–10.3) | 94.6% | 97.9% | 17.6% | 0.03 |
| In-the-Wild | 6,000 (3,000) | 10.1% (9.3–10.8) | 89.0% | 85.0% | 6.9% | 0.03 |

What this says:

- The pretrained speech features are far better than the hand-made baseline. The baseline is worse than a coin flip
  on In-the-Wild (59.7%): what it learned about the 2019 lab recordings points the wrong way on internet audio.
- The clean-trained wav2vec model looks excellent in the lab (5.6%) but nearly fails on internet deepfakes (41.8%),
  where it flags 98% of *real* voices as fake. In-lab testing alone would have hidden this.
- The phone-trained model is the only one that holds up across all three test sets.
- On ASVspoof 5 it flags 17.6% of real voices. Almost all of that comes from codec-processed clips (section 3);
  on ASVspoof 5 clips with no codec it flags 0%.

Full tables for all four models: `results/tables_overall.md`.

## 3. New, unseen cloning systems (the most important test)

### ASVspoof 2019 eval, per system (app's model)

11 of these 13 systems were never used to make training data. A16 and A19 are the same systems as training A04 and A06.

| System | Type | EER | Fakes caught |
|---|---|---|---|
| A07 | TTS: RNN + WORLD + GAN post-filter | 0.1% | 100% |
| A08 | TTS: neural source-filter | 0.1% | 100% |
| A09 | TTS: Vocaine vocoder | 0.0% | 100% |
| **A10** | **TTS: Tacotron 2 + WaveRNN** | **15.2%** | **8%** |
| A11 | TTS: Tacotron 2 + Griffin-Lim | 5.9% | 35% |
| A12 | TTS: RNN + WaveNet | 1.3% | 90% |
| A13 | TTS+VC: concatenation + filtering | 0.0% | 100% |
| A14 | TTS+VC: LSTM + STRAIGHT | 0.1% | 100% |
| A15 | TTS+VC: LSTM + WaveNet | 0.8% | 92% |
| A16 | same as training A04 | 0.5% | 98% |
| A17 | VC: VAE + waveform filtering | 0.1% | 100% |
| A18 | VC: i-vector + MFCC vocoder | 0.2% | 98% |
| A19 | same as training A06 | 0.3% | 98% |

The model's main blind spot in this set is **A10 (Tacotron 2 + WaveRNN)**: it catches only 8% of those fakes at
its threshold. A10 is a high-quality neural text-to-speech system, and published work on this dataset also reports it as one
of the harder systems to detect. A11 (Tacotron 2 again, with a simpler vocoder) is the second weakest.
Both share the Tacotron 2 front end, which is a hint that it is the way the speech is *planned* (rhythm and
pitch from Tacotron 2) rather than the vocoder that hides it. That is a guess I have not tested.

### ASVspoof 5, per system (app's model, all codecs mixed)

| System | Type | Clips | EER | Fakes caught |
|---|---|---|---|---|
| A17 | TTS: ZMM-TTS | 624 | 14.0% | 95% |
| A18 | adversarial: A17 + Malafide | 593 | 9.5% | 100% |
| A19 | TTS: MaryTTS | 521 | 2.7% | 100% |
| A20 | adversarial: A12 + Malafide | 539 | 2.4% | 100% |
| A21 | TTS: ToucanTTS + BigVGAN | 622 | 4.5% | 100% |
| A22 | TTS: variant of ToucanTTS | 570 | 5.4% | 100% |
| A23 | adversarial: ToucanTTS + Malafide | 634 | 3.8% | 100% |
| A24 | VC: ASR-based | 581 | 9.5% | 100% |
| A25 | VC: DiffVC (diffusion) | 605 | 4.6% | 100% |
| A26 | VC: A16 + original noise | 623 | 5.4% | 100% |
| A27 | adversarial: A26 + Malacopula | 592 | 3.0% | 100% |
| **A28** | **zero-shot voice cloning: YourTTS** | 572 | **20.1%** | **72%** |
| A29 | zero-shot voice cloning: XTTS | 627 | 11.2% | 99% |
| A30 | adversarial: A17 + Malafide + Malacopula | 606 | 7.6% | 100% |
| A31 | adversarial: A22 + Malacopula | 616 | 5.2% | 100% |
| A32 | adversarial: DiffVC + Malacopula | 651 | 2.6% | 100% |

(ASVspoof 5 numbers A17–A32 are that dataset's own names; they are different systems from ASVspoof 2019's A17–A19.)

The two "zero-shot" cloning tools, which copy a voice from a few seconds of audio and are the closest thing in
these datasets to what a scammer would use, are the hardest: **YourTTS is the weakest result in this table**
(20.1% EER, 72% caught). The "adversarial" systems, built on purpose to fool detectors, did not fool this one
much; they were made against other detectors, not this one.

### ASVspoof 5 by codec (app's model)

| Codec | What it is | Clips | EER | Fakes caught | Real voices wrongly flagged |
|---|---|---|---|---|---|
| none | no codec | 2,496 | 1.7% | 96% | 0% |
| C01 | Opus, wideband | 909 | 7.8% | 99% | 21% |
| C02 | AMR, wideband | 919 | 6.1% | 99% | 16% |
| C03 | Speex, wideband | 862 | 8.8% | 99% | 25% |
| C04 | Encodec (neural codec) | 863 | 18.7% | 99% | **65%** |
| C05 | MP3 | 915 | 1.1% | 99% | 2% |
| C06 | M4A (AAC) | 796 | 2.3% | 98% | 4% |
| C07 | MP3 + Encodec | 905 | 20.5% | 100% | **60%** |
| C08 | Opus, narrowband (phone) | 911 | 15.9% | 97% | 21% |
| C09 | AMR, narrowband (mobile phone) | 791 | 5.8% | 97% | 11% |
| C10 | Speex, narrowband (phone) | 911 | 8.1% | 98% | 27% |
| C11 | played and re-recorded through phones / Bluetooth | 881 | 2.9% | 96% | 1% |

MP3 and AAC (normal music and voice-message formats) barely matter. **Encodec**, a compressor that is itself a
neural network, makes real voices sound machine-made to the model: 60–65% of real voices get flagged. This makes
sense: Encodec rebuilds the audio with a neural network, which is close to what a speech generator does at its
last step. Opus and Speex also raise false alarms to around 20–27%.

## 4. Phone-quality audio

| Condition | ASVspoof 2019 (4,600 clips): EER / caught / wrongly flagged | In-the-Wild (2,000 clips): EER / caught / wrongly flagged |
|---|---|---|
| clean (same clips, no damage) | 3.7% / 86% / 0% | 10.2% / 86% / 8% |
| landline (μ-law) | 7.2% / 75% / 0% | 9.4% / 67% / 2% |
| mobile (AMR 12.2k) | 6.8% / 66% / 0% | 11.8% / 55% / 1% |
| mobile_noisy (AMR 7.4k + noise) | 9.9% / 48% / 0% | 16.0% / 42% / 2% |

The other models on the same audio (EER / caught / wrongly flagged):

| Condition | Baseline LFCC, ASV19 | wav2vec clean-trained, ASV19 | Baseline LFCC, ITW | wav2vec clean-trained, ITW |
|---|---|---|---|---|
| landline | 37.0% / 17% / 2% | 19.3% / 100% / 90% | 56.5% / 17% / 17% | 22.3% / 94% / 55% |
| mobile | 36.2% / 20% / 3% | 25.2% / 100% / 98% | 53.7% / 19% / 15% | 26.5% / 96% / 77% |
| mobile_noisy | 42.8% / 16% / 6% | 37.6% / 99% / 98% | 48.1% / 19% / 13% | 27.9% / 98% / 85% |

What this says:

- Without phone training, the wav2vec model calls almost *everything* on a phone line fake (90–98% of real voices
  flagged): phone damage itself looks "unnatural" to it.
- With phone training, the false alarms stay near zero, and the separation (EER) only gets a bit worse
  (3.7% → 6.8% on mobile). But fewer fakes cross the threshold: on a noisy mobile line it catches under half.
  The model becomes *cautious* on phone audio, not *confused*.
- So on a phone line, a "No signs of AI found" answer is much weaker evidence than on a clean recording.

## 5. What the app actually says

The app does not use a single threshold. It says **"Signs of an AI voice"** at 70% or more, **"Can't tell"**
between 30% and 70%, and **"No signs of AI found"** at 30% or less. On the test sets (app's model):

| Test | Fakes → "AI" | Fakes → "No signs" | Real → "AI" | Real → "No signs" | "Can't tell" (all clips) |
|---|---|---|---|---|---|
| ASVspoof 2019 eval | 83.4% | 12.0% | 0.0% | 100.0% | 4.1% |
| ASVspoof 5 | 96.6% | 1.3% | 15.1% | 79.4% | 2.8% |
| In-the-Wild | 78.7% | 9.5% | 4.3% | 89.4% | 9.1% |
| ASVspoof 2019, simulated mobile call | 58.8% | 27.2% | 0.0% | 100.0% | 7.9% |
| In-the-Wild, simulated mobile call | 44.6% | 34.8% | 0.8% | 98.0% | 10.9% |
| In-the-Wild, noisy mobile call | 31.0% | 45.5% | 0.8% | 96.1% | 13.3% |

When it says "Signs of an AI voice", it was right about 95–100% of the time (lowest: 94.9% on In-the-Wild) on every test set above.
When it says "No signs of AI found", how often that is right depends heavily on how common fakes are in what you
give it. In the ASVspoof 2019 test, 9 clips in 10 are fake, so even a 12% miss rate means about half of its
"No signs" answers there were actually fakes (48% right). On In-the-Wild (half real, half fake) its "No signs"
answers were right 90% of the time. This is the base-rate problem: the same model can look reliable or not,
depending on what it is used on.

These band statistics were computed after the test (on the stored test scores) to describe the app; the 30% and
70% cut-offs were set before looking at them and were not changed afterwards. Stored in `results/app_bands.json`.

## 6. Things I found along the way

### The silence shortcut

ASVspoof 2019 has a known flaw: real and fake clips have different amounts of silence at the start and end
(Müller et al., 2021). A model can learn "long silence = real" and look excellent without listening to the
voice at all. I tested this directly by training the same wav2vec model *without* cutting the silence:

| | ASVspoof 2019 eval EER | In-the-Wild EER |
|---|---|---|
| silence cut (normal) | 5.6% | 41.8% |
| silence not cut | **0.4%** | 41.5% |

Keeping the silence makes the lab score 14 times better (0.4%) and changes nothing on real-world audio. That
"improvement" is the shortcut. Every other model here cuts silence first.

### Picking settings in the lab is not enough (after-the-fact check)

**This is an after-the-fact check, run after seeing the main results. It was not used to make any choice.**
The phone model changed two things at once: the training audio (added phone-damaged copies) and the layer
(7 instead of 2–4). To see which mattered, I trained the two mixed versions:

| Training audio | Layer | ASV19 EER | ITW EER / wrongly flagged | ASV5 EER / wrongly flagged | ITW mobile EER / wrongly flagged |
|---|---|---|---|---|---|
| clean | 2–4 | 5.6% | 41.8% / 98.2% | 26.7% / 76.3% | 26.5% / 77.3% |
| clean | 7 | 2.4% | 11.0% / 38.8% | 12.0% / 49.9% | 10.8% / 63.7% |
| clean + phone | 2–4 | 6.5% | 53.4% / 91.8% | 24.1% / 44.2% | 32.8% / 21.0% |
| clean + phone (the app) | 7 | 4.0% | 10.1% / 6.9% | 9.6% / 17.6% | 11.8% / 1.2% |

- **The layer** decides whether the model can *separate* real from fake on internet audio at all (EER 11% with
  layer 7 vs 42–53% with layers 2–4). The lowest layers mostly hear the recording conditions, which differ
  between datasets; layer 7 is a bit deeper, closer to the voice itself.
- **The phone training** keeps the threshold sensible on unfamiliar audio: without it, layer 7 flags 39–64% of
  real voices on new data.
- The clean-trained layer-7 model is even better on the 2019 lab test (2.4%), but the lab-based selection picked
  layers 2–4, which fail in the real world. **In-lab validation with held-out attacks was not enough to pick a
  model that generalises to new recording conditions.** If I did this again, I would hold out a whole different
  dataset during selection, not just different attack systems.

### Calibration

The app's model has calibration error 0.03 on ASVspoof 5 and In-the-Wild and 0.09 on ASVspoof 2019 eval, so its
percentages are roughly honest there. On phone audio it gets worse (0.08–0.22): it says "maybe" when it should
say "probably". The baseline (0.16–0.48) and the clean wav2vec model (0.18–0.49) are badly calibrated on
unfamiliar audio.

## 7. Limits and what is untested

- **No real phone calls.** Phone audio is simulated with codecs and synthetic noise. ASVspoof 5's C11 (played and
  re-recorded through phones and Bluetooth) is the closest real-device test and looked fine (2.9% EER), but it
  is one condition.
- **No real microphone recordings of my own**, so the app's "record from microphone" path is untested for
  accuracy. (By the project rules, no real person's voice was recorded or cloned.)
- **No newest commercial tools.** The newest systems tested are YourTTS and XTTS (ASVspoof 5, 2024) and the
  In-the-Wild deepfakes (collected up to 2022). Commercial services such as ElevenLabs were not tested, and
  newer systems may be harder.
- **English only.** All test audio is English.
- **Samples, not whole datasets.** ASVspoof 5 is a 12,159-clip slice of one archive part (about 1.5 GB of 85 GB);
  ASVspoof 2019 dev and eval are slices in archive order; In-the-Wild is a random 6,000 of 31,779. The 95% ranges
  cover sampling noise inside these sets, not other datasets.
- **Length.** Tests used the first 6 seconds after cutting silence. The app splits longer clips into 6-second
  windows (3 s apart) and averages their scores; that averaging was not tested separately.
- **Regularisation at the edge of the grid** for the clean model (see section 1).
- **A detector can be attacked.** Someone who has this model could tune a fake to slip past it, as the
  adversarial ASVspoof 5 systems did against other detectors.
- **"Real" does not mean safe.** A scam can use a real voice, a recording of a real voice, or no voice at all.

## 8. How to reproduce

```
python scripts/fetch_data.py asv_train   # and asv_dev, asv_eval, itw, asv5 (sizes in DATA.md)
bash scripts/extract_all.sh               # wav2vec + LFCC features, 3 low-priority workers, GPU
python -m experiments.run select
python -m experiments.run select_phone
python -m experiments.run final
python -m experiments.run ablate          # the after-the-fact check in section 6
python -m experiments.report              # writes results/tables_*.md and results/summary.json
python -m pytest tests                    # 5 sanity tests (metrics, phone simulation, trimming)
```

Hardware used: one NVIDIA RTX 4080 (16 GB) in a home PC, wav2vec capped at 4 GB of GPU memory, at most 3
low-priority worker processes.

## 9. The online demo's model

The online demo (https://4d1t-codezz.github.io/voice-guard/) runs the model inside the visitor's browser. To make
that download small enough, the model is cut down and rounded
([`scripts/export_web_model.py`](scripts/export_web_model.py)):

- **Cut down:** only wav2vec 2.0 up to layer 7 is kept, because layer 7 is all the app uses. This changes nothing
  (the difference from the full model's layer 7 was exactly 0 on a test input).
- **Rounded:** the transformer's weights are stored as 8-bit integers, one scale per output column
  ("per-channel"). Size: 140 MB, down from 405 MB at full precision and 1.2 GB for the whole network.

Does the rounding change the answers? I ran the browser model (the same ONNX file, on CPU) on the same test clips,
with the same trimming and phone simulation, and compared it with the tested model
([`experiments/check_web_model.py`](experiments/check_web_model.py), `results/web_model_check.json`). These are the
phone-test subsets from section 4, so the "full model" numbers differ slightly from the main tables. The 50% line
is used for fakes caught and reals flagged.

| Test clips | Clips | Same app verdict (real / can't tell / AI) | Fakes caught: full → browser | Real voices flagged: full → browser | EER: full → browser |
|---|---:|---:|---:|---:|---:|
| ASVspoof 2019 eval, clean | 4,600 | 99.2% | 86.2% → 85.5% | 0.1% → 0.1% | 3.7% → 3.7% |
| In-the-Wild, clean | 2,000 | 97.5% | 85.5% → 84.2% | 7.8% → 7.3% | 10.2% → 10.6% |
| In-the-Wild, simulated mobile call | 2,000 | 96.7% | 55.0% → 53.0% | 1.2% → 1.2% | 11.8% → 11.9% |

So the browser version is very slightly more likely to call a voice real: it misses about 1 to 2 more fakes in
every 100. The scores of the two models correlate at 0.999 or more on every set.

**A first try was worse.** With one scale per weight matrix (plain 8-bit), the browser model caught only 48.3% of
fakes on the mobile-call test instead of 55.0%. Measuring this, not assuming the rounding was harmless, is what
caught it.

### Browsers tested

The live site was tested with automated, muted browsers (no sound played; Playwright and Puppeteer) on Windows:
the opening steps, all four sample clips, uploads in six formats, the results table, a reload, and no sideways
scrolling on a phone-width screen. Times are on a desktop PC (one processor thread for the model).

| Browser | Samples right/wrong as expected | MP3 / M4A / OGG / WAV uploads | AMR file | Microphone |
|---|---|---|---|---|
| Chrome 1280 px | yes | all work | clear message | works (fake mic playing clip B: 100% AI) |
| Chrome, Android phone emulation (Pixel 7) | yes | all work | clear message | not tested |
| Firefox 162 (Mozilla's build), 1280 px and 390 px | yes | all work | clear message | works (fake mic tone) |
| WebKit (Safari's engine), desktop and iPhone 15 emulation | yes | WAV works; others: message* | clear message | not tested |

\* The WebKit test build for Windows has no audio decoder at all, so it can only read WAV, which the page now does
itself. Real Safari does have one. This test found a real bug: the first version crashed in WebKit with "Can't find
variable: OfflineAudioContext". The page now decodes audio three ways: the browser's decoder at 16 kHz; at
48 kHz with its own resampling if a browser refuses 16 kHz (older Safari); or its own WAV reader. In Chrome, all
three ways gave the same verdict on 11 test files, with AI scores up to 8 points apart (clip C: 5% vs 13%),
because the resampling differs.

Speed: the first check downloads the 140 MB model (16 s on a home connection), then about 1 to 2 seconds per 6
seconds of audio. A 15-second clip takes about 14 s because the page also re-checks it with the high
frequencies removed.

**Still untested:** a real iPhone or Android phone, real Safari on a Mac, Edge, a real microphone (only the
browsers' fake microphones), and the browsers' own decoders on more than these few files (the accuracy check above
decoded clips in Python). Browsers cannot open AMR or GSM phone recordings.
