# Voice Guard

Listens to a recording (a voicemail or a call clip) and estimates whether the voice is a real person or
AI-generated, with a confidence level and a short reason. Made to help with AI voice-clone scam calls.
It is a second opinion, not proof.

- **How it works, in plain words, plus likely interview questions:** [HOW_IT_WORKS.md](HOW_IT_WORKS.md)
- **Every test result and how it was measured:** [RESULTS.md](RESULTS.md)
- **Data sources, licences and sizes:** [DATA.md](DATA.md)

Headline (equal error rate, lower is better; the app's model):
4.0% on ASVspoof 2019 lab fakes (mostly systems it never trained on), 9.6% on ASVspoof 5 (newer cloning tools),
10.1% on real deepfakes posted online. On simulated phone calls it rarely flags real voices, but only flags about
half of the fakes. Never tested on real phone calls.

## Run the web app

```
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m app.server
```

Then open http://127.0.0.1:8765. The first start downloads the wav2vec 2.0 XLS-R model (about 1.2 GB) from
Hugging Face. It runs on a CPU too, just slower. The trained classifier is in `models/ssl_phone.npz` (tiny).
Uploaded clips are checked in memory and not saved. No sound plays until you press play.

## Layout

- `voiceguard/` audio loading, silence trimming, phone simulation, features, classifier, metrics, the detector
- `scripts/` partial dataset downloads (only the needed files, using HTTP range requests), feature extraction queue
- `experiments/` selection, final training and testing, report tables
- `app/` FastAPI server and the web page (Archivo type, no frameworks)
- `results/` all measured numbers (JSON) and tables; `models/` trained classifiers
- `tests/` sanity tests: `python -m pytest tests`
