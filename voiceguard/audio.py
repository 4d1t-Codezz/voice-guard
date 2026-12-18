"""Loading audio, and making it sound like a phone call.

Everything the model sees is mono, 16,000 samples per second (16 kHz).
"""
import subprocess

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

SR = 16000

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:  # pragma: no cover
    FFMPEG = "ffmpeg"


def load(path, max_seconds=None):
    """Read any audio file and return mono float32 at 16 kHz."""
    try:
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
    except Exception:
        # formats soundfile can't read (mp3, m4a, webm from a browser mic): let ffmpeg decode
        x, sr = decode_with_ffmpeg(path), SR
    if sr != SR:
        x = resample(x, sr, SR)
    if max_seconds:
        x = x[: int(max_seconds * SR)]
    return x.astype(np.float32)


def trim_silence(x, top_db=40, frame=400, hop=160, keep=0.05):
    """Cut quiet parts at the start and end (anything 40 dB below the loudest moment).
    Why: in ASVspoof 2019 the real and fake clips have different amounts of silence at the
    ends, so a model can "cheat" by timing the silence instead of listening to the voice
    (Mueller et al., Interspeech 2021). Trimming takes that shortcut away."""
    if len(x) < frame:
        return x
    n = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    db = 10 * np.log10(np.mean(x[idx] ** 2, axis=1) + 1e-12)
    loud = np.where(db > db.max() - top_db)[0]
    if len(loud) == 0:
        return x
    pad = int(keep * SR)
    a = max(0, loud[0] * hop - pad)
    b = min(len(x), loud[-1] * hop + frame + pad)
    y = x[a:b]
    return y if len(y) >= SR // 2 else x


def decode_with_ffmpeg(path_or_bytes):
    args = [FFMPEG, "-hide_banner", "-loglevel", "error"]
    if isinstance(path_or_bytes, (bytes, bytearray)):
        args += ["-i", "pipe:0"]
        inp = bytes(path_or_bytes)
    else:
        args += ["-i", str(path_or_bytes)]
        inp = None
    args += ["-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"]
    out = subprocess.run(args, input=inp, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def resample(x, sr_in, sr_out):
    from math import gcd
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def _ffmpeg_codec(x8k, enc_args, fmt):
    """Encode 8 kHz audio with a codec and decode it straight back."""
    pcm = (np.clip(x8k, -1, 1) * 32767).astype("<i2").tobytes()
    enc = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "s16le", "-ar", "8000", "-ac", "1", "-i", "pipe:0",
         *enc_args, "-f", fmt, "pipe:1"], input=pcm, capture_output=True, check=True).stdout
    dec = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-f", fmt,
         *(["-ar", "8000", "-ac", "1"] if fmt in ("mulaw", "alaw") else []), "-i", "pipe:0",
         "-ar", "8000", "-ac", "1", "-f", "s16le", "pipe:1"], input=enc, capture_output=True, check=True).stdout
    y = np.frombuffer(dec, dtype="<i2").astype(np.float32) / 32767
    return y


def colored_noise(n, rng, kind="pink"):
    """Synthetic background noise (no recordings needed). Pink noise sounds like a busy room / wind."""
    white = rng.standard_normal(n)
    if kind == "white":
        return white
    f = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    freqs[0] = freqs[1]
    f = f / np.sqrt(freqs) if kind == "pink" else f / freqs
    y = np.fft.irfft(f, n)
    return y / (np.std(y) + 1e-9)


def add_noise(x, snr_db, rng, kind="pink"):
    p = np.mean(x ** 2) + 1e-12
    noise = colored_noise(len(x), rng, kind)
    noise *= np.sqrt(p / (10 ** (snr_db / 10)))
    return (x + noise).astype(np.float32)


# The phone conditions we test. Each one is a recipe applied to a clean 16 kHz clip.
PHONE_CONDITIONS = {
    "clean": None,
    # old landline / many internet calls: 8 kHz, telephone band 300-3400 Hz, G.711 mu-law
    "landline": dict(codec="mulaw", snr=None),
    # mobile call: AMR narrowband at 12.2 kbit/s (the normal GSM/3G voice codec)
    "mobile": dict(codec="amr12", snr=None),
    # bad mobile line with background noise: AMR 7.4 kbit/s plus pink noise at 15 dB
    "mobile_noisy": dict(codec="amr7", snr=15),
}


def phone(x, condition, seed=0):
    """Make a clean 16 kHz clip sound like `condition`, returned again at 16 kHz."""
    spec = PHONE_CONDITIONS[condition]
    if spec is None:
        return x
    rng = np.random.default_rng(seed)
    y = x
    if spec["snr"] is not None:
        y = add_noise(y, spec["snr"], rng)
    y = resample(y, SR, 8000)
    sos = butter(4, [300, 3400], btype="bandpass", fs=8000, output="sos")
    y = sosfiltfilt(sos, y).astype(np.float32)
    peak = np.max(np.abs(y)) + 1e-9
    if peak > 0.99:
        y = y / peak * 0.99
    if spec["codec"] == "mulaw":
        y = _ffmpeg_codec(y, ["-c:a", "pcm_mulaw"], "mulaw")
    elif spec["codec"] == "amr12":
        y = _ffmpeg_codec(y, ["-c:a", "libopencore_amrnb", "-b:a", "12.2k"], "amr")
    elif spec["codec"] == "amr7":
        y = _ffmpeg_codec(y, ["-c:a", "libopencore_amrnb", "-b:a", "7.4k"], "amr")
    y = resample(y, 8000, SR)
    return y[: len(x)].astype(np.float32)


def random_phone(x, rng):
    """For training: a random phone-like degradation (different settings from the test recipes)."""
    choice = rng.integers(0, 4)
    y = x
    if rng.random() < 0.5:
        y = add_noise(y, rng.uniform(5, 30), rng, kind=["white", "brown"][rng.integers(0, 2)])
    if choice == 0:
        return y.astype(np.float32)  # noise only, full band
    y8 = resample(y, SR, 8000)
    lo, hi = rng.uniform(150, 400), rng.uniform(3000, 3800)
    sos = butter(4, [lo, hi], btype="bandpass", fs=8000, output="sos")
    y8 = sosfiltfilt(sos, y8).astype(np.float32)
    y8 = y8 / (np.max(np.abs(y8)) + 1e-9) * 0.9
    if choice == 2:
        y8 = _ffmpeg_codec(y8, ["-c:a", "libopencore_amrnb", "-b:a", str(rng.choice(["4.75k", "5.9k", "10.2k"]))], "amr")
    elif choice == 3:
        y8 = _ffmpeg_codec(y8, ["-c:a", "libgsm"], "gsm")
    return resample(y8, 8000, SR)[: len(x)].astype(np.float32)
