"""Does the small browser model (8-bit, layer 7 only) give the same answers as the tested model?

Runs the exported ONNX model on the exact same test clips (same trimming, same phone damage,
same seeds) and compares its scores with the stored scores of the tested model.

    python -m experiments.check_web_model runs/web [max_clips_per_set] [model_file] [out_name]

Writes results/web_model_check.json.
"""
import json
import os
import sys
import time
import zlib

import numpy as np
import onnxruntime as ort
import psutil

from voiceguard.audio import SR, load, phone, trim_silence
from voiceguard.metrics import eer, rates

ROOT = os.path.join(os.path.dirname(__file__), "..")
FEATS = os.path.join(ROOT, "runs", "feats")
TAGS = [t for t in os.environ.get("VG_TAGS", "itw__clean__sub,itw__mobile__sub,asv19_eval__clean__sub").split(",")]


def wave(path, cond, seed):
    x = trim_silence(load(path))[: int(6.0 * SR)]
    return x if cond == "clean" else phone(x, cond, seed=seed)


def main(model_dir, max_n=None, model_file="encoder-l7.int8.onnx", out_name="web_model_check.json"):
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 3
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(os.path.join(model_dir, model_file), so, providers=["CPUExecutionProvider"])
    head = json.load(open(os.path.join(model_dir, "head.json")))
    w, b = np.array(head["w"], np.float32), head["b"]
    pa, pb = head["platt_a"], head["platt_b"]
    prob = lambda s: 1 / (1 + np.exp(-np.clip(pa * s + pb, -50, 50)))
    out = {}
    for tag in TAGS:
        d = np.load(os.path.join(FEATS, tag + ".npz"))
        keys = list(d["keys"])
        meta = d["meta"]
        paths, labels = meta[:, keys.index("path")], meta[:, keys.index("label")].astype(int)
        ref = d["ssl"][:, head["layer"]].astype(np.float32) @ w + b      # tested model (GPU, fp16)
        cond = tag.split("__")[1]
        seed_base = zlib.crc32(tag.encode()) % 100000
        idx = np.arange(len(paths))
        if max_n and len(idx) > max_n:  # keep real/fake balance: take an even spread
            idx = idx[np.linspace(0, len(idx) - 1, max_n).astype(int)]
        got = np.zeros(len(idx), np.float32)
        t0 = time.time()
        for j, i in enumerate(idx):
            x = wave(paths[i], cond, seed_base + i).astype(np.float32)
            got[j] = sess.run(None, {"audio": x[None]})[0][0] @ w + b
            if j % 250 == 0:
                print(f"{tag}: {j}/{len(idx)}  {(j + 1) / (time.time() - t0):.1f} clips/s", flush=True)
        r, y = ref[idx], labels[idx]
        thr = -pb / pa   # calibrated p = 50%
        res = dict(n=int(len(idx)), n_real=int((y == 0).sum()),
                   score_corr=float(np.corrcoef(r, got)[0, 1]),
                   mean_abs_p_diff=float(np.abs(prob(r) - prob(got)).mean()),
                   app_verdict_agreement=float((np.digitize(prob(r), [0.3, 0.7]) == np.digitize(prob(got), [0.3, 0.7])).mean()),
                   tested=dict(eer=eer(r, y)[0], **rates(r, y, thr)),
                   browser=dict(eer=eer(got, y)[0], **rates(got, y, thr)))
        out[tag] = res
        print(tag, json.dumps(res), flush=True)
    json.dump(out, open(os.path.join(ROOT, "results", out_name), "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[1]) if len(a) > 1 and a[1] != "all" else None, *a[2:4])
