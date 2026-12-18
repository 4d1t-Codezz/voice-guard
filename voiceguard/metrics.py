"""How we score a detector.

score: a number per clip, higher = more likely AI-made.
label: 1 = AI-made, 0 = real.

EER (equal error rate): move the decision threshold until "real voices wrongly flagged as AI"
and "AI voices wrongly passed as real" happen equally often. That shared error rate is the EER.
Lower is better; 50% is coin-flipping. It does not depend on picking a threshold, which is why
research papers use it.

Accuracy: share of clips judged correctly at ONE fixed threshold, chosen in advance on the
tuning (dev) set. This is what a user of the app actually experiences.
"""
import numpy as np


def eer(scores, labels):
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, int)
    order = np.argsort(scores)
    s, l = scores[order], labels[order]
    n_pos, n_neg = l.sum(), (1 - l).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")
    # threshold just above s[i]: fakes at or below are missed, reals above are false alarms
    miss = np.concatenate([[0], np.cumsum(l)]) / n_pos
    fa = 1 - np.concatenate([[0], np.cumsum(1 - l)]) / n_neg
    i = np.argmin(np.abs(miss - fa))
    thr = s[i - 1] if i > 0 else s[0] - 1e-6  # clips scoring above thr are called AI-made
    return float((miss[i] + fa[i]) / 2), float(thr)


def rates(scores, labels, thr):
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, int)
    pred = scores > thr
    acc = float((pred == labels.astype(bool)).mean())
    fake_caught = float(pred[labels == 1].mean()) if (labels == 1).any() else float("nan")
    real_flagged = float(pred[labels == 0].mean()) if (labels == 0).any() else float("nan")
    return dict(accuracy=acc, fakes_caught=fake_caught, reals_flagged=real_flagged)


def bootstrap_eer(scores, labels, n=200, seed=0):
    """95% range of the EER if we had drawn a different sample of clips of the same size."""
    rng = np.random.default_rng(seed)
    scores, labels = np.asarray(scores), np.asarray(labels)
    pos, neg = np.where(labels == 1)[0], np.where(labels == 0)[0]
    vals = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(eer(scores[idx], labels[idx])[0])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def ece(probs, labels, bins=10):
    """Expected calibration error: when the app says "80% sure", is it right about 80% of the time?
    0 = perfectly honest confidence. Uses the probability of the predicted class."""
    probs, labels = np.asarray(probs, float), np.asarray(labels, int)
    conf = np.maximum(probs, 1 - probs)
    correct = (probs > 0.5) == labels.astype(bool)
    edges = np.linspace(0.5, 1.0, bins + 1)
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf >= a) & (conf < b) if b < 1 else (conf >= a)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)
