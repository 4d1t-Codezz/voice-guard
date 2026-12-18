"""Quick checks that the measuring tools measure what they claim.  Run:  .venv/Scripts/python -m pytest -q"""
import numpy as np

from voiceguard.audio import SR, phone, trim_silence
from voiceguard.detector import band_share_above
from voiceguard.metrics import ece, eer, rates


def test_eer_perfect_and_random():
    y = np.array([0] * 500 + [1] * 500)
    assert eer(np.r_[np.zeros(500), np.ones(500)], y)[0] == 0.0
    rng = np.random.default_rng(0)
    e = eer(rng.random(1000), y)[0]
    assert 0.4 < e < 0.6


def test_eer_known_value():
    # 10 reals at 0..9, 10 fakes at 5..14: best threshold leaves 5 errors on each side -> 25%
    s = np.r_[np.arange(10), np.arange(5, 15)].astype(float)
    y = np.r_[np.zeros(10), np.ones(10)]
    e, thr = eer(s, y)
    assert abs(e - 0.25) < 0.051
    r = rates(s, y, thr)
    assert abs(r["fakes_caught"] - (1 - e)) < 0.11


def test_ece_honest_vs_overconfident():
    rng = np.random.default_rng(1)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)       # probabilities that are exactly right
    assert ece(p, y) < 0.02
    assert ece(np.where(p > 0.5, 0.99, 0.01), y) > 0.2  # always "99% sure": badly calibrated


def _speech_like(seconds=3.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    x = sum(np.sin(2 * np.pi * f * t) / (i + 1) for i, f in enumerate([140, 280, 420, 1200, 2500, 5000, 6500]))
    x = x * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)) + 0.01 * rng.standard_normal(len(t))
    return (0.3 * x / np.abs(x).max()).astype(np.float32)


def test_phone_conditions_remove_high_frequencies():
    x = _speech_like()
    assert band_share_above(x) > 0.01
    for c in ["landline", "mobile", "mobile_noisy"]:
        y = phone(x, c)
        assert len(y) == len(x)
        assert band_share_above(y) < 0.0005, c


def test_trim_silence():
    x = _speech_like(2.0)
    padded = np.r_[np.zeros(SR), x, np.zeros(SR)].astype(np.float32)
    y = trim_silence(padded)
    assert abs(len(y) - len(x)) < 0.2 * SR
