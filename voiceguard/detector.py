"""Check one clip: verdict, confidence and plain-language reasons. Used by the web app."""
import json
import os

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .audio import SR, trim_silence
from .features import SSLEmbedder
from .model import LogReg

MODELS = os.path.join(os.path.dirname(__file__), "..", "models")

WINDOW = 6.0   # seconds per piece the model listens to (the tests used up to 6 s per clip)
HOP = 3.0      # pieces overlap by half


def band_share_above(x, hz=4000):
    """Share of the sound energy above `hz`. Phone calls have almost none above 4 kHz."""
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return float(spec[f > hz].sum() / (spec.sum() + 1e-12))


def lowpass(x, hz=3800):
    sos = butter(8, hz, btype="low", fs=SR, output="sos")
    return sosfiltfilt(sos, x).astype(np.float32)


class Detector:
    def __init__(self, name="ssl_phone", device=None):
        d = np.load(os.path.join(MODELS, name + ".npz"))
        self.kind = json.loads(str(d["kind"]))
        self.lr = LogReg.from_state(d)
        self.a, self.b = float(d["platt_a"]), float(d["platt_b"])
        self.emb = SSLEmbedder(device=device)
        self.name = name

    def _features(self, waves):
        layers = self.kind if isinstance(self.kind, list) else [self.kind]
        f = self.emb(waves, layers=layers)
        return f.mean(1)

    def _prob(self, score):
        return 1 / (1 + np.exp(-np.clip(self.a * score + self.b, -50, 50)))

    def pieces(self, x):
        n, w, h = len(x), int(WINDOW * SR), int(HOP * SR)
        if n <= w + h // 2:
            return [(0, n)]
        starts = list(range(0, n - w + 1, h))
        if starts[-1] + w < n:
            starts.append(n - w)
        return [(s, s + w) for s in starts]

    def check(self, x):
        x = trim_silence(x)
        dur = len(x) / SR
        spans = self.pieces(x)
        waves = [x[a:b] for a, b in spans]
        scores = self.lr.score(self._features(waves))
        overall_score = float(np.mean(scores))
        p = float(self._prob(overall_score))
        timeline = [dict(start=a / SR, end=b / SR, p_ai=float(self._prob(s))) for (a, b), s in zip(spans, scores)]

        # Clue 1: does the evidence sit in the high frequencies? Score again with everything above 3.8 kHz removed.
        high = band_share_above(x)
        phone_like = high < 0.0005
        p_low = None
        if not phone_like:
            s_low = self.lr.score(self._features([lowpass(w) for w in waves]))
            p_low = float(self._prob(np.mean(s_low)))

        reasons = []
        if phone_like:
            reasons.append("This sounds like phone-quality audio: almost no sound above 4 kHz. Phone audio hides many of "
                           "the clues the model listens for, so treat this result with extra caution.")
        if len(timeline) > 1:
            top = max(timeline, key=lambda t: t["p_ai"])
            low = min(timeline, key=lambda t: t["p_ai"])
            if top["p_ai"] - low["p_ai"] > 0.3:
                reasons.append(f"The part from {top['start']:.1f} s to {top['end']:.1f} s sounded the most machine-made "
                               f"({round(100 * top['p_ai'])}%), the part from {low['start']:.1f} s to {low['end']:.1f} s "
                               f"the least ({round(100 * low['p_ai'])}%).")
        if p_low is not None:
            if p >= 0.5 and p - p_low > 0.25:
                reasons.append("Most of the evidence is in the high frequencies (above about 4 kHz): with those removed, "
                               f"the AI score falls from {round(100 * p)}% to {round(100 * p_low)}%. Speech generators "
                               "often leave faint artefacts up there that people rarely notice.")
            elif p >= 0.5:
                reasons.append("The evidence is spread through the voice itself, not only the high frequencies: with "
                               f"everything above 4 kHz removed the AI score stays at {round(100 * p_low)}%.")
        if p <= 0.3:
            reasons.insert(0, "The patterns it learned to link with computer-made speech did not stand out in this "
                              "voice. That is not proof: in tests it let some fakes through, more often on phone audio.")
        elif p < 0.7:
            reasons.insert(0, "Some patterns linked with computer-made speech are there, but not clearly enough "
                              "to say either way.")
        if dur < 2:
            reasons.append(f"The clip is short ({dur:.1f} s of sound after trimming silence). Short clips give less to go on.")

        if p >= 0.7:
            verdict = "ai"
        elif p <= 0.3:
            verdict = "real"
        else:
            verdict = "unsure"
        return dict(verdict=verdict, p_ai=p, seconds=dur, phone_like=phone_like, high_freq_share=high,
                    p_ai_without_high=p_low, timeline=timeline, reasons=reasons, model=self.name)
