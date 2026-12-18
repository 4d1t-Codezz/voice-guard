"""Turn results/*.json into the tables in RESULTS.md and the summary the web app shows.

    python -m experiments.report
"""
import json
import os

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")

ASV19_NAMES = {
    "A07": "TTS: RNN + WORLD + GAN post-filter", "A08": "TTS: neural source-filter", "A09": "TTS: Vocaine vocoder",
    "A10": "TTS: Tacotron 2 + WaveRNN", "A11": "TTS: Tacotron 2 + Griffin-Lim", "A12": "TTS: RNN + WaveNet",
    "A13": "TTS+VC: concatenation + filtering", "A14": "TTS+VC: LSTM + STRAIGHT", "A15": "TTS+VC: LSTM + WaveNet",
    "A16": "TTS: concatenation (same as training A04)", "A17": "VC: VAE + waveform filtering",
    "A18": "VC: i-vector + MFCC vocoder", "A19": "VC: spectral filtering (same as training A06)",
}
ASV5_NAMES = {
    "A17": "TTS: ZMM-TTS", "A18": "adversarial: A17 + Malafide", "A19": "TTS: MaryTTS",
    "A20": "adversarial: A12 + Malafide", "A21": "TTS: ToucanTTS + BigVGAN", "A22": "TTS: variant of ToucanTTS",
    "A23": "adversarial: ToucanTTS + Malafide", "A24": "VC: ASR-based", "A25": "VC: DiffVC (diffusion)",
    "A26": "VC: A16 + original noise", "A27": "adversarial: A26 + Malacopula",
    "A28": "zero-shot voice cloning: YourTTS", "A29": "zero-shot voice cloning: XTTS",
    "A30": "adversarial: A17 + Malafide + Malacopula", "A31": "adversarial: A22 + Malacopula",
    "A32": "adversarial: DiffVC + Malacopula",
}
CODEC_NAMES = {
    "-": "no codec", "C01": "Opus, wideband", "C02": "AMR, wideband", "C03": "Speex, wideband",
    "C04": "Encodec (neural codec)", "C05": "MP3", "C06": "M4A (AAC)", "C07": "MP3 + Encodec",
    "C08": "Opus, narrowband (phone)", "C09": "AMR, narrowband (mobile phone)",
    "C10": "Speex, narrowband (phone)", "C11": "played and re-recorded through phones / Bluetooth",
}
MODEL_NAMES = {
    "baseline_lfcc": "Baseline (LFCC + logistic regression)",
    "ssl": "wav2vec 2.0 features + logistic regression",
    "ssl_phone": "same, also trained on phone-damaged copies",
    "ssl_notrim": "wav2vec 2.0, silence NOT trimmed",
}


def p(x, d=1):
    return "n/a" if x is None or x != x else f"{100 * x:.{d}f}%"


def overall_row(name, o):
    lo, hi = o["eer_95"]
    return (f"| {name} | {o['n']:,} ({o['n_real']:,} real) | {p(o['eer'])} ({p(lo)} to {p(hi)}) | {p(o['accuracy'])} "
            f"| {p(o['fakes_caught'])} | {p(o['reals_flagged'])} | {o['ece']:.2f} |")


HEAD = ("| Test | Clips | Equal error rate (95% range) | Accuracy | Fakes caught | Real voices wrongly flagged | "
        "Calibration error |\n|---|---|---|---|---|---|---|")


def main():
    R = json.load(open(os.path.join(RES, "results.json")))
    out = []
    w = out.append
    for model in [m for m in MODEL_NAMES if m in R]:
        r = R[model]
        w(f"### {MODEL_NAMES[model]}\n")
        w(f"Features: `{r['kind']}`; regularisation {r['l2']}; trained on {', '.join(r['train'])}; "
          f"tuning-set EER {p(r['dev_eer'], 2)}.\n")
        w(HEAD)
        for key, t in r["tests"].items():
            w(overall_row(key, t["overall"]))
        w("")
    open(os.path.join(RES, "tables_overall.md"), "w", encoding="utf-8").write("\n".join(out))

    # per attack, ASVspoof 2019 eval
    out = []
    w = out.append
    models = [m for m in ["baseline_lfcc", "ssl", "ssl_phone"] if m in R and "asv19_eval" in R[m]["tests"]]
    w("| Attack | System | In training? | " + " | ".join(f"{MODEL_NAMES[m]}: EER / caught" for m in models) + " |")
    w("|---|---|---|" + "---|" * len(models))
    for a, nm in ASV19_NAMES.items():
        seen = "same system" if a in ("A16", "A19") else "no"
        cells = []
        for m in models:
            pa = R[m]["tests"]["asv19_eval"]["per_attack"].get(a)
            cells.append(f"{p(pa['eer'])} / {p(pa['fakes_caught'], 0)}" if pa else "n/a")
        w(f"| {a} | {nm} | {seen} | " + " | ".join(cells) + " |")
    open(os.path.join(RES, "tables_asv19_attacks.md"), "w", encoding="utf-8").write("\n".join(out))

    # per attack and codec, ASVspoof 5
    out = []
    w = out.append
    models = [m for m in ["baseline_lfcc", "ssl", "ssl_phone"] if m in R and "asv5" in R[m]["tests"]]
    if models:
        w("| Attack | System | n | " + " | ".join(f"{MODEL_NAMES[m]}: EER / caught" for m in models) + " |")
        w("|---|---|---|" + "---|" * len(models))
        for a, nm in ASV5_NAMES.items():
            cells, n = [], 0
            for m in models:
                pa = R[m]["tests"]["asv5"]["per_attack"].get(a)
                n = pa["n"] if pa else n
                cells.append(f"{p(pa['eer'])} / {p(pa['fakes_caught'], 0)}" if pa else "n/a")
            w(f"| {a} | {nm} | {n} | " + " | ".join(cells) + " |")
        w("\n| Codec | What it is | n | " + " | ".join(f"{MODEL_NAMES[m]}: EER / caught / wrongly flagged" for m in models) + " |")
        w("|---|---|---|" + "---|" * len(models))
        for c, nm in CODEC_NAMES.items():
            cells, n = [], 0
            for m in models:
                pc = R[m]["tests"]["asv5"].get("per_codec", {}).get(c)
                n = pc["n"] if pc else n
                cells.append(f"{p(pc['eer'])} / {p(pc['fakes_caught'], 0)} / {p(pc['reals_flagged'], 0)}" if pc else "n/a")
            w(f"| {c} | {nm} | {n} | " + " | ".join(cells) + " |")
    open(os.path.join(RES, "tables_asv5.md"), "w", encoding="utf-8").write("\n".join(out))

    # phone conditions
    out = []
    w = out.append
    models = [m for m in ["baseline_lfcc", "ssl", "ssl_phone"] if m in R]
    for base in ["asv19_eval_sub", "itw_sub"]:
        w(f"\n**{base}**\n")
        w("| Condition | " + " | ".join(f"{MODEL_NAMES[m]}: EER / caught / wrongly flagged" for m in models) + " |")
        w("|---|" + "---|" * len(models))
        for c in ["clean", "landline", "mobile", "mobile_noisy"]:
            cells = []
            for m in models:
                t = R[m]["tests"].get(f"{base}:{c}")
                o = t["overall"] if t else None
                cells.append(f"{p(o['eer'])} / {p(o['fakes_caught'], 0)} / {p(o['reals_flagged'], 0)}" if o else "n/a")
            w(f"| {c} | " + " | ".join(cells) + " |")
    open(os.path.join(RES, "tables_phone.md"), "w", encoding="utf-8").write("\n".join(out))

    # layer selection
    sel = json.load(open(os.path.join(RES, "selection.json")))
    out = ["| Features | Best regularisation | Held-out-attack EER (dev) | Dev EER, seen attacks |", "|---|---|---|---|"]
    best = {}
    for v in sel.values():
        k = json.dumps(v["kind"])
        if k not in best or v["held_out_attack_eer"] < best[k]["held_out_attack_eer"]:
            best[k] = v
    for k, v in best.items():
        out.append(f"| {k} | {v['l2']} | {p(v['held_out_attack_eer'], 2)} | {p(v['dev_eer_seen'], 2)} |")
    open(os.path.join(RES, "tables_selection.md"), "w", encoding="utf-8").write("\n".join(out))

    # summary for the web app: the model the app uses
    app_model = "ssl_phone" if "ssl_phone" in R else "ssl"
    T = R[app_model]["tests"]
    rows = []

    def add(key, name, what):
        if key in T:
            o = T[key]["overall"]
            rows.append(dict(name=name, what=what, n=o["n"], eer=o["eer"], fakes_caught=o["fakes_caught"],
                             reals_flagged=o["reals_flagged"]))

    add("asv19_eval", "Lab recordings, mostly new fake-making systems",
        "ASVspoof 2019: 13 speech generators, 11 of them never seen in training")
    add("asv5", "Newer generators, incl. voice-cloning tools",
        "ASVspoof 5: 16 systems from 2023–24, many clips compressed by codecs")
    add("itw", "Real deepfakes posted online",
        "In-the-Wild: politicians and celebrities, real vs. fake clips from the internet")
    add("asv19_eval_sub:mobile", "Lab recordings, as heard through a mobile call",
        "simulated: 8 kHz, AMR-NB 12.2 kbit/s codec")
    add("asv19_eval_sub:mobile_noisy", "Same, bad line with background noise",
        "simulated: AMR-NB 7.4 kbit/s plus noise")
    add("itw_sub:mobile", "Online deepfakes, as heard through a mobile call", "simulated AMR-NB 12.2 kbit/s")
    json.dump(dict(model=app_model, rows=rows,
                   note="Numbers for the model this app uses. Measured once, after every setting was fixed."),
              open(os.path.join(RES, "summary.json"), "w"), indent=1)
    print("tables written to results/")


if __name__ == "__main__":
    main()
