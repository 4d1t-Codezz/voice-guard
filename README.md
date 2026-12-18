<h1 align="center">Voice Guard</h1>

<p align="center"><b>Is the voice on that voicemail a real person, or an AI clone?</b><br>
Upload a clip and get a verdict, how sure the model is, and what it noticed in the audio.<br>
Tested on 42,000+ recordings it never trained on. The places where it fails are reported here too.</p>

<p align="center">
  <img src="docs/app-intro.png" width="820" alt="Voice Guard opening screen: 'The voice on the phone sounds like your grandson. It might not be him.'">
</p>

---

## Why

Scammers can copy someone's voice from a few seconds of audio, often a video posted online, then call that
person's family with a fake emergency and ask for money right away. The FBI warned about exactly this in
[December 2024](https://www.ic3.gov/PSA/2024/PSA241203), and the FTC in
[March 2023](https://consumer.ftc.gov/consumer-alerts/2023/03/scammers-use-ai-enhance-their-family-emergency-schemes).

Voice Guard gives a **second opinion** on a recording. It is not proof. The best protection still doesn't need
software: hang up, call the person back on a number you already have, and agree on a family code word.

## What it looks like

<table>
<tr>
<td width="50%"><img src="docs/app-samples.png" alt="Four sample clips, each checked: three right, one fake missed on purpose"></td>
<td width="50%"><img src="docs/app-result.png" alt="A result card: 'Signs of an AI voice', 100% chance it's AI, with a reason"></td>
</tr>
<tr>
<td>Four sample clips to try. One fake comes from the kind of system it misses most often, and it's left in on purpose.</td>
<td>A result: verdict, a confidence meter, and a plain-language reason.</td>
</tr>
</table>

## How it works

```mermaid
flowchart LR
    A[Voicemail or call clip] --> B[Cut silence<br/>keep 6 s windows]
    B --> C[wav2vec 2.0 XLS-R<br/>frozen speech model<br/>layer 7 → 1,024 numbers]
    C --> D[Logistic regression<br/>1,024 learned weights]
    D --> E[Calibrated %<br/>chance it's AI]
    E --> F{Verdict}
    F -->|≥ 70%| G[Signs of an AI voice]
    F -->|30–70%| H[Can't tell]
    F -->|≤ 30%| I[No signs of AI found]
```

A big speech model from Meta (trained on ~436,000 hours of unlabeled speech, never on deepfakes) turns the audio
into 1,024 numbers that describe how the voice sounds. A tiny classifier on top learns which patterns point to a
speech generator. Only those 1,024 weights are trained, so it trains in seconds on a home PC and has little room
to memorise its training data. It was also trained on **phone-damaged copies** of every clip, so a phone line
alone doesn't look "fake" to it.

The full explanation in plain words, with likely interview questions, is in **[HOW_IT_WORKS.md](HOW_IT_WORKS.md)**.

## How well it works

<p align="center"><img src="docs/eer.png" width="760" alt="Equal error rate: Voice Guard 4.0%, 9.6%, 10.1% vs baseline 23.3%, 36.8%, 59.7%"></p>

All three test sets were kept away from training and scored **once**, after every setting was fixed. 11 of the
13 systems in the lab test, and all 16 in ASVspoof 5, were never heard in training. The In-the-Wild set holds
real deepfakes of politicians and celebrities that were posted online.

<p align="center"><img src="docs/phone.png" width="760" alt="On phone audio: fakes caught 86% clean, 67% landline, 55% mobile, 42% noisy mobile; real voices flagged 8%, 2%, 1%, 2%"></p>

**Phone audio is its weak spot.** On a phone line it hardly ever accuses a real person, but it catches fewer
fakes, under half on a noisy mobile call. (This chart counts a clip as caught at 50% or more. The app only says
"Signs of an AI voice" at 70% or more, so it is even more cautious.)

### Where it fails

| What | Result | Why (best guess) |
|---|---|---|
| Tacotron 2 + WaveRNN (2018 text-to-speech) | catches **8%** of its fakes | very natural rhythm and pitch; the clues are small |
| YourTTS (free voice-cloning tool) | catches **72%** (most other systems: 95–100%) | zero-shot cloning, the closest thing here to a scam tool |
| Real voices squeezed by Encodec (a neural audio compressor) | **60–65%** wrongly flagged | Encodec rebuilds audio with a neural network, much like a voice generator does |
| Noisy mobile call | catches **42%** | phone codecs throw away the high-frequency detail |

**Never tested:** real phone calls (all phone tests are simulated with real codecs), real microphone recordings,
languages other than English, and the newest paid cloning services.

### Two things I found along the way

- **The silence trick.** In the most-used training dataset, real and fake clips have different amounts of
  silence. Leave the silence in, and the lab error rate drops from 5.6% to **0.4%**, while on real deepfakes
  nothing improves (41.8% → 41.5%). The model had learned to measure silence, not voices. Voice Guard cuts the
  silence before doing anything else.
- **The lab picked the wrong model.** The settings that won careful in-lab selection scored 5.6% in the lab but
  **41.8%** on internet deepfakes, flagging 98% of real people. Switching to a deeper layer and training on
  phone-damaged audio brought that down to 10.1%. Lab testing alone would have hidden the problem.

Every number, and how it was measured, is in **[RESULTS.md](RESULTS.md)**. Data sources and licences are in
**[DATA.md](DATA.md)**.

## Run it

Needs Python 3.11+. Runs on a CPU too; an NVIDIA GPU makes it faster.

```
git clone https://github.com/4d1t-Codezz/voice-guard
cd voice-guard
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m app.server
```

Open http://127.0.0.1:8765. The first start downloads the wav2vec 2.0 model (about 1.2 GB) from Hugging Face.
Clips are checked on your own computer and are not saved. Nothing plays until you press play.
(On macOS or Linux, use `.venv/bin/` instead of `.venv\Scripts\`.)

To rebuild every result from scratch (downloads about 7 GB of public datasets):

```
python scripts/fetch_data.py asv_train      # also: asv_dev, asv_eval, itw, asv5
bash scripts/extract_all.sh
python -m experiments.run select
python -m experiments.run select_phone
python -m experiments.run final
python -m experiments.report
python -m pytest tests
```

## What's inside

| Folder | What it holds |
|---|---|
| `voiceguard/` | audio loading, silence trimming, phone simulation, features, classifier, metrics, the detector |
| `scripts/` | partial dataset downloads (HTTP range requests fetch only the files needed from 8 GB archives), feature extraction, chart drawing |
| `experiments/` | setting selection, final training and testing, report tables |
| `app/` | FastAPI server and a plain HTML/CSS/JS page |
| `results/` | every measured number (JSON) and the tables |
| `models/` | the trained classifiers (a few KB each) |

## Credits

- **ASVspoof 2019 LA**: Wang, Yamagishi, Todisco et al., *Computer Speech & Language*, 2020. ODC-By 1.0. Real
  speech from the VCTK corpus (University of Edinburgh). The four sample clips come from this set.
- **ASVspoof 5**: Wang, Delgado, Tak et al., 2025. ODC-By 1.0.
- **In-the-Wild**: Müller et al., "Does Audio Deepfake Detection Generalize?", Interspeech 2022. Used for testing only;
  none of its audio is in this repository.
- **wav2vec 2.0 XLS-R 300M**: Babu et al., Interspeech 2022 (Meta AI). Apache 2.0.
- **Archivo** typeface by Omnibus-Type. SIL Open Font License.

No real person's voice was recorded or cloned for this project.

Code: MIT licence (see [LICENSE](LICENSE)). Datasets and the font keep their own licences.
