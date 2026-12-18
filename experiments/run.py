"""All experiments, start to finish. Each stage writes JSON into results/.

    python -m experiments.run select   # choose the layer and settings, using train + dev only
    python -m experiments.run final    # train final models, then test once on every test set

The rule: every choice (which layer, how much regularisation, the threshold, the calibration)
is made on ASVspoof 2019 train + dev. Test sets are only scored at the very end.
"""
import json
import os
import sys
import time

import numpy as np

from voiceguard.metrics import bootstrap_eer, ece, eer, rates
from voiceguard.model import LogReg, Platt

HERE = os.path.dirname(__file__)
FEATS = os.path.join(HERE, "..", "runs", "feats")
RESULTS = os.path.join(HERE, "..", "results")
MODELS = os.path.join(HERE, "..", "models")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)

L2S = [1e-4, 1e-3, 1e-2]
FOLDS = [("A01", "A02"), ("A03", "A04"), ("A05", "A06")]

# ASVspoof 2019 eval attacks that reuse a training system
SAME_AS_TRAINING = {"A16", "A19"}


def load(tag):
    d = np.load(os.path.join(FEATS, tag + ".npz"))
    keys = list(d["keys"])
    meta = {k: d["meta"][:, i] for i, k in enumerate(keys)}
    meta["label"] = meta["label"].astype(int)
    return dict(ssl=d["ssl"], lfcc=d["lfcc"], **meta)


def feat(D, kind):
    """kind = 'lfcc' or an int layer number, or a tuple of layers (averaged)."""
    if kind == "lfcc":
        return D["lfcc"].astype(np.float32)
    if isinstance(kind, (tuple, list)):
        return D["ssl"][:, list(kind)].astype(np.float32).mean(1)
    return D["ssl"][:, kind].astype(np.float32)


def _cat(a, b):
    return {k: np.concatenate([a[k], b[k]]) for k in a}


def stage_select(phone=False):
    """Choose features and regularisation using only ASVspoof 2019 train + dev.
    Score = EER on attacks left out of training (three folds), so we pick what generalises to
    NEW fake-making systems, not what memorises the six training systems.
    phone=True: the same, but training and validation clips include the phone-damaged copies."""
    tr, dv = load("asv19_train__clean"), load("asv19_dev__clean")
    if phone:
        tr = _cat(tr, load("asv19_train__aug"))
        dv = _cat(dv, load("asv19_dev__aug"))
    out = {}
    # candidates: the LFCC baseline, each of the 25 layers alone, and the average of 3 neighbouring layers
    kinds = ["lfcc"] + list(range(25)) + [list(range(k, k + 3)) for k in range(0, 23, 2)]
    t0 = time.time()
    for kind in kinds:
        Xtr, Xdv = feat(tr, kind), feat(dv, kind)
        for l2 in L2S:
            fold_eers = []
            for held in FOLDS:
                mtr = ~np.isin(tr["attack"], held)
                mdv = np.isin(dv["attack"], held) | (dv["label"] == 0)
                m = LogReg(l2).fit(Xtr[mtr], tr["label"][mtr])
                fold_eers.append(eer(m.score(Xdv[mdv]), dv["label"][mdv])[0])
            # also the ordinary dev EER with all training attacks (seen attacks)
            m = LogReg(l2).fit(Xtr, tr["label"])
            seen = eer(m.score(Xdv), dv["label"])[0]
            key = f"{kind}|{l2}"
            out[key] = dict(kind=kind, l2=l2, held_out_attack_eer=float(np.mean(fold_eers)),
                            folds=fold_eers, dev_eer_seen=seen)
            print(f"{key:12s} held-out-attack EER {100 * np.mean(fold_eers):6.2f}%   dev (seen) {100 * seen:5.2f}%"
                  f"   [{time.time() - t0:.0f}s]", flush=True)
    json.dump(out, open(os.path.join(RESULTS, "selection_phone.json" if phone else "selection.json"), "w"), indent=1)


def best_setting(prefix_filter, phone=False):
    sel = json.load(open(os.path.join(RESULTS, "selection_phone.json" if phone else "selection.json")))
    cands = [v for v in sel.values() if prefix_filter(v["kind"])]
    best = min(cands, key=lambda v: v["held_out_attack_eer"])
    return best["kind"], best["l2"]


def summarize(scores, probs, labels, thr):
    e, _ = eer(scores, labels)
    lo, hi = bootstrap_eer(scores, labels)
    r = rates(scores, labels, thr)
    return dict(n=int(len(labels)), n_fake=int(labels.sum()), n_real=int((1 - labels).sum()),
                eer=e, eer_95=[lo, hi], **r, ece=ece(probs, labels))


def fakes_only(scores, labels, thr):
    """For a group with only fakes (one attack), EER needs the real clips too: we pair the
    attack's fakes with all real clips of the same test set."""
    return float((np.asarray(scores) > thr).mean())


def evaluate(name, model, kind, platt, thr, D):
    X = feat(D, kind)
    s = model.score(X)
    p = platt.prob(s)
    y = D["label"]
    res = dict(overall=summarize(s, p, y, thr))
    real = y == 0
    per_attack = {}
    for a in sorted(set(D["attack"]) - {"real"}):
        m = (D["attack"] == a) | real
        per_attack[a] = dict(eer=eer(s[m], y[m])[0], fakes_caught=fakes_only(s[D["attack"] == a], None, thr),
                             n=int((D["attack"] == a).sum()))
    res["per_attack"] = per_attack
    if len(set(D["codec"])) > 1:
        per_codec = {}
        for c in sorted(set(D["codec"])):
            m = D["codec"] == c
            if len(set(y[m])) == 2:
                per_codec[c] = summarize(s[m], p[m], y[m], thr)
        res["per_codec"] = per_codec
    res["scores"] = dict(score=s.tolist(), label=y.tolist(), attack=list(D["attack"]))
    return res


def train_final(kind, l2, train_tags, dev_tags, name):
    trs = [load(t) for t in train_tags]
    X = np.concatenate([feat(d, kind) for d in trs])
    y = np.concatenate([d["label"] for d in trs])
    m = LogReg(l2).fit(X, y)
    dvs = [load(t) for t in dev_tags]
    sdv = np.concatenate([m.score(feat(d, kind)) for d in dvs])
    ydv = np.concatenate([d["label"] for d in dvs])
    platt = Platt().fit(sdv, ydv)
    # the app says "AI" when the calibrated probability is above 0.5; this is that point as a raw score
    thr = -platt.b / platt.a
    dev_eer = eer(sdv, ydv)[0]
    state = m.state()
    np.savez(os.path.join(MODELS, name + ".npz"), **state, platt_a=platt.a, platt_b=platt.b, thr=thr,
             kind=json.dumps(kind), train=json.dumps(train_tags), dev=json.dumps(dev_tags))
    return m, platt, thr, dev_eer


TESTS = [
    # (result key, feature file)
    ("asv19_eval", "asv19_eval__clean"),
    ("itw", "itw__clean"),
    ("asv5", "asv5__clean"),
    ("asv19_eval_sub:clean", "asv19_eval__clean__sub"),
    ("asv19_eval_sub:landline", "asv19_eval__landline__sub"),
    ("asv19_eval_sub:mobile", "asv19_eval__mobile__sub"),
    ("asv19_eval_sub:mobile_noisy", "asv19_eval__mobile_noisy__sub"),
    ("itw_sub:clean", "itw__clean__sub"),
    ("itw_sub:landline", "itw__landline__sub"),
    ("itw_sub:mobile", "itw__mobile__sub"),
    ("itw_sub:mobile_noisy", "itw__mobile_noisy__sub"),
]


def stage_final():
    ssl_kind, ssl_l2 = best_setting(lambda k: k != "lfcc")
    lf_kind, lf_l2 = best_setting(lambda k: k == "lfcc")
    ph_kind, ph_l2 = best_setting(lambda k: k != "lfcc", phone=True)
    print("chosen:", ssl_kind, ssl_l2, "| phone model:", ph_kind, ph_l2, "| baseline:", lf_kind, lf_l2)
    configs = {
        "baseline_lfcc": (lf_kind, lf_l2, ["asv19_train__clean"], ["asv19_dev__clean"]),
        "ssl": (ssl_kind, ssl_l2, ["asv19_train__clean"], ["asv19_dev__clean"]),
        "ssl_phone": (ph_kind, ph_l2, ["asv19_train__clean", "asv19_train__aug"],
                      ["asv19_dev__clean", "asv19_dev__aug"]),
    }
    if os.path.exists(os.path.join(FEATS, "asv19_train__clean__notrim.npz")):
        configs["ssl_notrim"] = (ssl_kind, ssl_l2, ["asv19_train__clean__notrim"], ["asv19_dev__clean__notrim"])
    allres = {}
    for name, (kind, l2, trt, dvt) in configs.items():
        if not all(os.path.exists(os.path.join(FEATS, t + ".npz")) for t in trt + dvt):
            print("skip", name, "(features missing)")
            continue
        m, platt, thr, dev_eer = train_final(kind, l2, trt, dvt, name)
        res = dict(kind=kind, l2=l2, train=trt, dev=dvt, dev_eer=dev_eer, threshold=thr, tests={})
        tests = TESTS if name != "ssl_notrim" else [
            ("asv19_eval", "asv19_eval__clean__notrim"), ("itw", "itw__clean__notrim")]
        for key, tag in tests:
            if not os.path.exists(os.path.join(FEATS, tag + ".npz")):
                continue
            r = evaluate(key, m, kind, platt, thr, load(tag))
            res["tests"][key] = r
            o = r["overall"]
            print(f"{name:14s} {key:28s} EER {100 * o['eer']:5.1f}%  acc {100 * o['accuracy']:5.1f}%"
                  f"  fakes caught {100 * o['fakes_caught']:5.1f}%  reals flagged {100 * o['reals_flagged']:5.1f}%", flush=True)
        allres[name] = res
    json.dump(allres, open(os.path.join(RESULTS, "results.json"), "w"))


def stage_ablate():
    """AFTER-THE-FACT analysis (run after seeing the test results, so it was NOT used to choose
    anything): the phone-trained model differs from the clean one in two ways, the layer and the
    training data. Swap them one at a time to see which one made the difference."""
    ssl_kind, ssl_l2 = best_setting(lambda k: k != "lfcc")
    ph_kind, ph_l2 = best_setting(lambda k: k != "lfcc", phone=True)
    configs = {
        "ablate_clean_train_phone_layer": (ph_kind, ph_l2, ["asv19_train__clean"], ["asv19_dev__clean"]),
        "ablate_phone_train_clean_layer": (ssl_kind, ssl_l2, ["asv19_train__clean", "asv19_train__aug"],
                                           ["asv19_dev__clean", "asv19_dev__aug"]),
    }
    keys = ["asv19_eval", "itw", "asv5", "asv19_eval_sub:mobile", "itw_sub:mobile"]
    allres = {}
    for name, (kind, l2, trt, dvt) in configs.items():
        m, platt, thr, dev_eer = train_final(kind, l2, trt, dvt, name)
        res = dict(kind=kind, l2=l2, train=trt, dev=dvt, dev_eer=dev_eer, threshold=thr, tests={})
        for key, tag in TESTS:
            if key in keys:
                r = evaluate(key, m, kind, platt, thr, load(tag))
                r.pop("scores")
                res["tests"][key] = r
                o = r["overall"]
                print(f"{name:32s} {key:24s} EER {100 * o['eer']:5.1f}%  fakes caught {100 * o['fakes_caught']:5.1f}%"
                      f"  reals flagged {100 * o['reals_flagged']:5.1f}%", flush=True)
        allres[name] = res
    json.dump(allres, open(os.path.join(RESULTS, "ablations.json"), "w"), indent=1)


if __name__ == "__main__":
    {"select": stage_select, "select_phone": lambda: stage_select(phone=True), "final": stage_final, "ablate": stage_ablate}[sys.argv[1]]()
