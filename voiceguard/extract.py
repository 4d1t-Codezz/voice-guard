"""Turn every clip of a set into features once, and save them, so training is fast.

    python -m voiceguard.extract asv19_train clean
    python -m voiceguard.extract asv19_train aug          (random phone-like damage, for training)
    python -m voiceguard.extract asv19_eval mobile --subset

Kind to this PC: at most 3 worker processes, all at low priority; the GPU does the heavy part.
Saves runs/feats/<set>__<condition>.npz (resumable in chunks).
"""
import argparse
import csv
import os
import sys
import time
import zlib

import numpy as np
import psutil
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from . import sets
from .audio import SR, load, phone, random_phone, trim_silence
from .features import SSLEmbedder, lfcc

MAX_SECONDS = 6.0
OUT = os.path.join(os.path.dirname(__file__), "..", "runs", "feats")

# which smaller subsets the phone tests use (encoding every clip 3 times would take hours)
PHONE_SUBSETS = {
    "asv19_eval": dict(per_group=200, real_n=2000),
    "itw": dict(per_group=1000, real_n=1000),
    "asv19_dev": dict(per_group=300, real_n=1200),
}


def low_priority():
    try:
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:
        pass
    torch.set_num_threads(1)


def _worker_init(_):
    low_priority()


class Clips(Dataset):
    def __init__(self, rows, cond, seed_base, trim=True):
        self.rows, self.cond, self.seed_base, self.trim = rows, cond, seed_base, trim

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x = load(self.rows[i]["path"])
        if self.trim:
            x = trim_silence(x)
        x = x[: int(MAX_SECONDS * SR)]
        if self.cond == "aug":
            x = random_phone(x, np.random.default_rng(self.seed_base + i))
        elif self.cond != "clean":
            x = phone(x, self.cond, seed=self.seed_base + i)
        return i, x, lfcc(x)


def collate(b):
    return [t[0] for t in b], [t[1] for t in b], np.stack([t[2] for t in b])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("cond", default="clean")
    ap.add_argument("--subset", action="store_true")
    ap.add_argument("--notrim", action="store_true", help="keep silence at the ends (to measure the silence shortcut)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    low_priority()
    rows = sets.get(a.set)
    if a.subset:
        rows = sets.balanced_subset(rows, **PHONE_SUBSETS[a.set])
    tag = f"{a.set}__{a.cond}" + ("__sub" if a.subset else "") + ("__notrim" if a.notrim else "")
    os.makedirs(OUT, exist_ok=True)
    dst = os.path.join(OUT, tag + ".npz")
    if os.path.exists(dst):
        print("already done", dst)
        return
    # sort by length so each batch has similar lengths (less padding, faster)
    lens = []
    for r in rows:
        try:
            info = sf.info(r["path"])
            lens.append(min(info.frames / info.samplerate, MAX_SECONDS))
        except Exception:
            lens.append(MAX_SECONDS)
    order = np.argsort(lens)
    rows = [rows[i] for i in order]
    ds = Clips(rows, a.cond, seed_base=zlib.crc32(tag.encode()) % 100000, trim=not a.notrim)
    dl = DataLoader(ds, batch_size=a.batch, num_workers=a.workers, collate_fn=collate,
                    worker_init_fn=_worker_init, persistent_workers=False, prefetch_factor=4)
    emb = SSLEmbedder()
    n = len(rows)
    ssl = np.zeros((n, 25, 1024), np.float16)
    lf = np.zeros((n, 120), np.float32)
    t0 = time.time()
    for bi, (idx, waves, lfs) in enumerate(dl):
        ssl[idx] = emb(waves).astype(np.float16)
        lf[idx] = lfs
        if bi % 50 == 0 and emb.device == "cuda":
            torch.cuda.empty_cache()  # give unused GPU memory back (batches change size)
        if bi % 100 == 0:
            done = (bi + 1) * a.batch
            print(f"{tag}: {done}/{n}  {done / (time.time() - t0):.1f} clips/s", flush=True)
    keys = ["path", "label", "attack", "speaker", "codec"]
    meta = np.array([[str(r[k]) for k in keys] for r in rows])
    np.savez(dst.replace(".npz", ".tmp.npz"), ssl=ssl, lfcc=lf, meta=meta, keys=np.array(keys))
    os.replace(dst.replace(".npz", ".tmp.npz"), dst)
    print("saved", dst, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
