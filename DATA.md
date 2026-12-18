# Data used by Voice Guard

Every clip used here comes from a public research dataset whose licence allows research use.
No voice of any real person was cloned or recorded for this project.

Only parts of the big archives were downloaded. `scripts/remote_zip.py` asks the server
for just the bytes of the chosen files (an HTTP "range request"), so the 7.6 GB and 8.2 GB
archives never had to be downloaded whole. The choice of files is seeded in
`scripts/fetch_data.py`, so running it again gets exactly the same files.
Audio lives in `data/` (not in git).

| Dataset | Used for | Licence | Archive size | Downloaded |
|---|---|---|---|---|
| ASVspoof 2019 LA | training, tuning, lab test | ODC-By 1.0 | 7.64 GB | about 3.3 GB (51,883 clips) |
| In-the-Wild | real-world test only | CC BY-SA 4.0 (Hugging Face card); the authors' Fraunhofer page says Apache 2.0 | 8.16 GB | about 1.5 GB (6,000 clips) |
| ASVspoof 5 (evaluation part) | test of newer cloning tools and real codecs only | ODC-By 1.0 | 84.8 GB (eval part) | 1.5 GB (about 12,000 clips) |

Total downloaded: about 6.3 GB, in three pieces, none over 3.3 GB.

## ASVspoof 2019, Logical Access (LA)

- Source: https://zenodo.org/records/6906306 (mirror of https://datashare.ed.ac.uk/handle/10283/3336), file `LA.zip`.
- Licence: Open Data Commons Attribution License (ODC-By) 1.0, stated in the archive's README and LICENSE.
- Citation: X. Wang, J. Yamagishi, M. Todisco et al., "ASVspoof 2019: A large-scale public database of synthesized,
  converted and replayed speech", Computer Speech & Language 64, 2020.
- What it is: real read speech from 107 speakers of the VCTK corpus (recorded in a studio), and fake versions made
  by 19 different speech-synthesis (TTS) and voice-conversion (VC) systems, named A01 to A19.
  The three parts have different speakers.
- What we took:
  - **train**: all 25,380 clips (2,580 real; 3,800 each from attacks A01 to A06).
  - **dev** (used to choose settings and the decision threshold): all 2,548 real clips plus 600 per attack (A01 to A06) = 6,148.
  - **eval** (the held-out lab test): all 7,355 real clips plus 1,000 per attack (A07 to A19) = 20,355.
- Why it matters: the eval part uses 13 attack systems, and 11 of them (A07 to A15, A17, A18) were never used to make
  the training data. A16 and A19 are the same systems as A04 and A06 from training.

| Attack | Type | System (from the ASVspoof 2019 paper) | In training? |
|---|---|---|---|
| A01 | TTS | neural acoustic model + WaveNet vocoder | yes |
| A02 | TTS | neural acoustic model + WORLD vocoder | yes |
| A03 | TTS | feed-forward network (Merlin) + WORLD | yes |
| A04 | TTS | waveform concatenation (MaryTTS) | yes |
| A05 | VC | VAE + WORLD | yes |
| A06 | VC | GMM-UBM spectral filtering | yes |
| A07 | TTS | RNN + WORLD + GAN post-filter | no |
| A08 | TTS | neural source-filter model | no |
| A09 | TTS | Vocaine vocoder | no |
| A10 | TTS | Tacotron 2 + WaveRNN | no |
| A11 | TTS | Tacotron 2 + Griffin-Lim | no |
| A12 | TTS | RNN + WaveNet | no |
| A13 | TTS+VC | waveform concatenation + filtering | no |
| A14 | TTS+VC | LSTM + STRAIGHT vocoder | no |
| A15 | TTS+VC | LSTM + WaveNet | no |
| A16 | TTS | same system as A04 | same as training |
| A17 | VC | VAE + waveform filtering | no |
| A18 | VC | i-vector + MFCC vocoder | no |
| A19 | VC | same system as A06 | same as training |

## In-the-Wild

- Source: https://huggingface.co/datasets/mueller91/In-The-Wild, file `release_in_the_wild.zip`
  (project page https://deepfake-demo.aisec.fraunhofer.de/in_the_wild).
- Licence: CC BY-SA 4.0 on the dataset card written by the dataset's author; the Fraunhofer project page has said
  Apache 2.0. Both allow research use with credit.
- Citation: N. M. Müller, P. Czempin, F. Dieckmann, A. Froghyar, K. Böttinger, "Does Audio Deepfake Detection
  Generalize?", Interspeech 2022.
- What it is: 31,779 clips of 58 politicians and celebrities taken from online videos: real speeches and interviews,
  and deepfakes of the same people that were posted online. 20.7 h real, 17.2 h fake. It is the closest public
  stand-in for "a deepfake someone actually made and put out in the world".
- What we took: 3,000 real and 3,000 fake clips, chosen at random (seed 2022).
- Used only for testing, never for training or for choosing settings.
- Not published: these are recordings of real, named people taken from the internet, so none of them are used as
  sample clips in the web app or put in the repository.

## ASVspoof 5 (evaluation part)

- Source: https://zenodo.org/records/14498691, first 1.5 GB of `flac_E_aa.tar` plus `ASVspoof5_protocols.tar.gz`.
- Licence: Open Data Commons Attribution License (ODC-By) 1.0 (`LICENSE.txt` in the record).
- Citation: X. Wang, H. Delgado, H. Tak et al., "ASVspoof 5: Design, collection and validation of resources for
  spoofing, deepfake, and adversarial attack detection using crowdsourced speech", arXiv:2502.08857, 2025.
- What it is: real crowd-sourced English speech (from Multilingual LibriSpeech, recorded by volunteers at home on
  their own microphones) and fakes from 16 newer systems (A17 to A32), including the zero-shot voice-cloning tools
  **YourTTS (A28)** and **XTTS (A29)**: tools that copy a voice from a few seconds of audio, the kind used in scam
  calls. A18, A20, A23, A27 and A30 to A32 are "adversarial" versions, deliberately altered to fool detectors.
  About three quarters of the clips were also passed through a codec (C01 to C11), including the narrowband
  phone codecs AMR-NB (C09), Opus-NB (C08) and Speex-NB (C10), and real phone/Bluetooth recordings (C11).
- Why the first 1.5 GB is a fair sample: the archive is sorted by file number, and the file numbers are shuffled
  with respect to attack and codec (checked against the protocol file: the first 100,000 numbers contain every
  attack and every codec in about the expected proportions).
- Used only for testing.

## Not used, and why

- **WaveFake** (Zenodo 5642694, CC BY-SA 4.0): 28.9 GB, and its real speech (LJSpeech, one speaker) would need
  another download. Left out to keep downloads small.
- **MLAAD** (Hugging Face mueller91/MLAAD, CC BY-NC 4.0): access needs a logged-in account and accepting the
  dataset's terms, which is the user's decision. It would add many modern TTS systems in many languages.
- **ASVspoof 2021 LA/DF**: same source speakers as 2019 plus transmission codecs; overlaps with what ASVspoof 5 gives us.

## Pretrained model

- wav2vec 2.0 XLS-R 300M, https://huggingface.co/facebook/wav2vec2-xls-r-300m, Apache 2.0 licence.
  A. Babu et al., "XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale", Interspeech 2022.
  It was trained on unlabeled speech only; it had never seen these datasets or any deepfake labels.

## Sample clips in the web app

The web app's sample clips are from ASVspoof 2019 LA eval (VCTK speakers who agreed to their recordings being
published; ODC-By allows redistribution with credit). The credit line is shown next to them.
