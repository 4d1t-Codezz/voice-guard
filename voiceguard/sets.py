"""The clip lists. label: 1 = AI-made (spoof / deepfake), 0 = real person (bona fide)."""
import csv
import os

ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "raw")


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def asv19(split):
    d = os.path.join(ROOT, "asvspoof2019")
    rows = _read(os.path.join(d, f"selected_{split}.csv"))
    return [dict(path=os.path.join(d, r["path"]), label=int(r["label"] == "spoof"),
                 attack=r["attack"] if r["label"] == "spoof" else "real", speaker=r["speaker"], codec="-")
            for r in rows]


def itw():
    d = os.path.join(ROOT, "in_the_wild")
    rows = _read(os.path.join(d, "selected.csv"))
    return [dict(path=os.path.join(d, r["path"]), label=int(r["label"] == "spoof"),
                 attack="itw_fake" if r["label"] == "spoof" else "real", speaker=r["speaker"], codec="-")
            for r in rows]


def asv5():
    d = os.path.join(ROOT, "asvspoof5")
    rows = _read(os.path.join(d, "selected_eval.csv"))
    return [dict(path=os.path.join(d, r["path"]), label=int(r["label"] == "spoof"),
                 attack=r["attack"] if r["label"] == "spoof" else "real", speaker=r["speaker"],
                 codec=r["codec"])
            for r in rows]


def get(name):
    return {"asv19_train": lambda: asv19("train"), "asv19_dev": lambda: asv19("dev"),
            "asv19_eval": lambda: asv19("eval"), "itw": itw, "asv5": asv5}[name]()


def balanced_subset(rows, per_group, key="attack", real_n=None, seed=7):
    """A smaller, seeded subset with `per_group` clips per attack and `real_n` real clips."""
    import random
    rng = random.Random(seed)
    out = []
    for g in sorted({r[key] for r in rows}):
        rs = [r for r in rows if r[key] == g]
        n = real_n if (g == "real" and real_n) else per_group
        out += rng.sample(rs, min(n, len(rs)))
    return out
