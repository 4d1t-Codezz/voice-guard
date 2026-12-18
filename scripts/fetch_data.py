"""Download the parts of the public datasets this project uses (see DATA.md).

Only the selected files are fetched, using HTTP range requests (remote_zip.py).
The selection is seeded, so running this again gives exactly the same files.

    python scripts/fetch_data.py asv_train
    python scripts/fetch_data.py asv_dev
    python scripts/fetch_data.py asv_eval
    python scripts/fetch_data.py itw
"""
import csv
import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
from remote_zip import fetch_members  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
ASV_URL = "https://zenodo.org/records/6906306/files/LA.zip?download=1"
ITW_URL = "https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/main/release_in_the_wild.zip"
ASV_DIR = os.path.join(ROOT, "asvspoof2019")
ITW_DIR = os.path.join(ROOT, "in_the_wild")

# how much of each split we take
DEV_CLIPS = 10000              # dev: 40% of the 24,844 dev clips, see asv_selection
EVAL_CLIPS = 24000             # eval: about a third of the 71,237 eval clips
ITW_PER_CLASS = 3000           # real and fake clips from In-the-Wild


def asv_protocol(split):
    name = {"train": "ASVspoof2019.LA.cm.train.trn.txt",
            "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
            "eval": "ASVspoof2019.LA.cm.eval.trl.txt"}[split]
    rows = []
    with open(os.path.join(ASV_DIR, "ASVspoof2019_LA_cm_protocols", name)) as f:
        for line in f:
            spk, utt, _, attack, label = line.split()
            rows.append((spk, utt, attack, label))
    return rows


def asv_selection(split):
    """train: every clip. dev and eval: the first N clips in the order they are stored in the
    archive. That order is shuffled with respect to attack (checked: every attack appears at
    about the same rate), so this is a random sample, and it can be fetched as one continuous
    byte range, which the Zenodo server allows (thousands of small requests got refused with
    "429 Too Many Requests")."""
    rows = asv_protocol(split)
    if split == "train":
        return rows
    from remote_zip import open_remote_zip
    folder = {"dev": "ASVspoof2019_LA_dev", "eval": "ASVspoof2019_LA_eval"}[split]
    by_utt = {r[1]: r for r in rows}
    zf, _ = open_remote_zip(ASV_URL)
    members = sorted((i for i in zf.infolist() if i.filename.startswith(f"LA/{folder}/flac/")
                      and i.filename.split("/")[-1][:-5] in by_utt), key=lambda i: i.header_offset)
    n = DEV_CLIPS if split == "dev" else EVAL_CLIPS
    return [by_utt[m.filename.split("/")[-1][:-5]] for m in members[:n]]


def fetch_asv(split):
    folder = {"train": "ASVspoof2019_LA_train", "dev": "ASVspoof2019_LA_dev", "eval": "ASVspoof2019_LA_eval"}[split]
    sel = asv_selection(split)
    names = [f"LA/{folder}/flac/{r[1]}.flac" for r in sel]
    fetch_members(ASV_URL, names, ASV_DIR, strip_prefix="LA/", threads=2)
    with open(os.path.join(ASV_DIR, f"selected_{split}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "speaker", "attack", "label"])
        for spk, utt, attack, label in sel:
            w.writerow([f"{folder}/flac/{utt}.flac", spk, attack, label])
    print(split, len(sel), "clips")


def fetch_itw():
    fetch_members(ITW_URL, ["release_in_the_wild/meta.csv"], ITW_DIR, strip_prefix="release_in_the_wild/")
    with open(os.path.join(ITW_DIR, "meta.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rng = random.Random(2022)
    keep = []
    for lab in ("bona-fide", "spoof"):
        rs = [r for r in rows if r["label"] == lab]
        keep += rng.sample(rs, min(ITW_PER_CLASS, len(rs)))
    names = [f"release_in_the_wild/{r['file']}" for r in keep]
    fetch_members(ITW_URL, names, ITW_DIR, strip_prefix="release_in_the_wild/")
    with open(os.path.join(ITW_DIR, "selected.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "speaker", "label"])
        for r in keep:
            w.writerow([r["file"], r["speaker"], "bonafide" if r["label"] == "bona-fide" else "spoof"])
    print("in-the-wild", len(keep), "clips")


ASV5_URL = "https://zenodo.org/records/14498691/files/flac_E_aa.tar?download=1"
ASV5_DIR = os.path.join(ROOT, "asvspoof5")
ASV5_BYTES = 1_500_000_000     # first 1.5 GB of the first of ten 8.5 GB evaluation archives


def fetch_asv5():
    """ASVspoof 5 evaluation files are in plain .tar archives sorted by file id.
    The ids are shuffled with respect to attack and codec, so the first 1.5 GB
    of the first archive is a fair random sample. We stream just those bytes."""
    import tarfile
    import urllib.request
    out = os.path.join(ASV5_DIR, "flac_E_eval")
    os.makedirs(out, exist_ok=True)
    req = urllib.request.Request(ASV5_URL, headers={"Range": f"bytes=0-{ASV5_BYTES - 1}"})
    n = 0
    with urllib.request.urlopen(req, timeout=300) as r:
        tf = tarfile.open(fileobj=r, mode="r|")
        try:
            for m in tf:
                if not m.isfile() or not m.name.endswith(".flac"):
                    continue
                f = tf.extractfile(m)
                data = f.read()
                if len(data) != m.size:
                    break
                dst = os.path.join(out, os.path.basename(m.name))
                with open(dst + ".part", "wb") as fh:
                    fh.write(data)
                os.replace(dst + ".part", dst)
                n += 1
                if n % 1000 == 0:
                    print(n, "files", flush=True)
        except (tarfile.ReadError, EOFError, OSError) as e:
            print("stopped at end of the partial download:", type(e).__name__)
    have = {f[:-5] for f in os.listdir(out) if f.endswith(".flac")}
    rows = []
    with open(os.path.join(ASV5_DIR, "ASVspoof5.eval.track_1.tsv")) as f:
        for line in f:
            p = line.split()
            if p[1] in have:
                rows.append(p)
    with open(os.path.join(ASV5_DIR, "selected_eval.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "speaker", "codec", "codec_q", "attack", "label"])
        for p in rows:
            w.writerow([f"flac_E_eval/{p[1]}.flac", p[0], p[3], p[4], p[7], p[8]])
    print("asvspoof5 eval sample", len(rows), "clips")


if __name__ == "__main__":
    what = sys.argv[1]
    if what.startswith("asv_"):
        fetch_asv(what[4:])
    elif what == "itw":
        fetch_itw()
    elif what == "asv5":
        fetch_asv5()
