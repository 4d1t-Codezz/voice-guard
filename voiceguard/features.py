"""The two ways this project turns a clip into numbers.

1. Baseline ("hand-made") features: LFCC, the classic feature from the ASVspoof challenges.
   We cut the clip into 20 ms frames, measure energy in 20 frequency bands spaced evenly
   from 0 to 8 kHz (linear, not the "mel" spacing that copies human hearing, because
   synthetic-speech artefacts often sit in the high frequencies people hear poorly),
   take a cosine transform, and add how fast each number changes (deltas).
   The clip is summarised by the average and spread of each number: 120 numbers.

2. Pretrained speech features: wav2vec 2.0 XLS-R (300M parameters, from Meta), a network
   that learned what speech sounds like from 436,000 hours of recordings in 128 languages,
   without any labels and without ever being shown deepfakes. We run the clip through it
   and average each of its 25 layers over time: 25 x 1024 numbers per clip.
"""
import numpy as np
import torch
from scipy.fft import dct
from scipy.signal import get_window

from .audio import SR

SSL_NAME = "facebook/wav2vec2-xls-r-300m"


# ---------------------------------------------------------------- 1. LFCC baseline
def lfcc(x, n_fft=512, win=320, hop=160, n_filters=20, n_ceps=20):
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])  # pre-emphasis: boost highs
    n_frames = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx] * get_window("hamming", win)[None, :]
    power = np.abs(np.fft.rfft(frames, n_fft)) ** 2
    # triangular filters spaced linearly from 0 to 8 kHz
    edges = np.linspace(0, n_fft // 2, n_filters + 2)
    bins = np.arange(n_fft // 2 + 1)
    fb = np.zeros((n_filters, len(bins)))
    for i in range(n_filters):
        l, c, r = edges[i], edges[i + 1], edges[i + 2]
        fb[i] = np.clip(np.minimum((bins - l) / (c - l), (r - bins) / (r - c)), 0, None)
    energies = np.log(power @ fb.T + 1e-10)
    ceps = dct(energies, type=2, axis=1, norm="ortho")[:, :n_ceps]

    def delta(f):
        p = np.pad(f, ((1, 1), (0, 0)), mode="edge")
        return (p[2:] - p[:-2]) / 2

    d1 = delta(ceps)
    d2 = delta(d1)
    feats = np.concatenate([ceps, d1, d2], axis=1)
    return np.concatenate([feats.mean(0), feats.std(0)]).astype(np.float32)


# ---------------------------------------------------------------- 2. pretrained (wav2vec 2.0 XLS-R)
class SSLEmbedder:
    def __init__(self, device=None, dtype=torch.float16, name=SSL_NAME):
        from transformers import Wav2Vec2Model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            dtype = torch.float32
        self.dtype = dtype
        self.model = Wav2Vec2Model.from_pretrained(name).to(self.device, dtype).eval()
        if self.device == "cuda":
            # never hold more than 4 GB of GPU memory: the PC is shared, and when PyTorch's cache grew
            # to the full 16 GB, Windows spilled it into system memory and everything slowed 10x
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, 4 * 1024 ** 3 / total))

    @torch.inference_mode()
    def __call__(self, waves, layers=None):
        """waves: list of 1-D float32 arrays at 16 kHz. Returns (n, n_layers, 1024) float32:
        each layer's output averaged over time (padding excluded)."""
        lens = [len(w) for w in waves]
        T = -(-max(lens) // 8000) * 8000  # round up to half a second: fewer different shapes, less GPU memory churn
        batch = np.zeros((len(waves), T), np.float32)
        mask = np.zeros((len(waves), T), np.int64)
        for i, w in enumerate(waves):
            w = (w - w.mean()) / (w.std() + 1e-7)  # same normalisation the model was trained with
            batch[i, : len(w)] = w
            mask[i, : len(w)] = 1
        xb = torch.from_numpy(batch).to(self.device, self.dtype)
        mb = torch.from_numpy(mask).to(self.device)
        out = self.model(xb, attention_mask=mb, output_hidden_states=True)
        flens = self.model._get_feat_extract_output_lengths(torch.tensor(lens)).to(self.device)
        n_frames = out.hidden_states[0].shape[1]
        fmask = (torch.arange(n_frames, device=self.device)[None, :] < flens[:, None]).float()[:, :, None]
        which = range(len(out.hidden_states)) if layers is None else layers
        # average each layer over time, one layer at a time (keeps GPU memory small)
        pooled = torch.stack([(out.hidden_states[k].float() * fmask).sum(1) / flens[:, None].float() for k in which], 1)
        del out, xb, mb
        return pooled.float().cpu().numpy()
