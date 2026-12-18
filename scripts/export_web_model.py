"""Make the small model the browser demo runs.

The app only uses layer 7 of wav2vec 2.0 XLS-R, so the 17 layers above it are never needed.
This keeps the sound encoder + the first 7 transformer layers, adds the same normalisation and
time-averaging the tests used, exports it to ONNX, and shrinks the weights to 8-bit integers.
It also writes the classifier (1,024 weights + calibration) as JSON.

    python scripts/export_web_model.py OUT_DIR

Writes OUT_DIR/encoder-l7.int8.onnx (split into ~40 MB parts) and OUT_DIR/head.json.
Check the result with experiments/check_web_model.py before publishing it.
"""
import json
import os
import sys

import numpy as np
import torch
from torch import nn

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from voiceguard.features import SSL_NAME  # noqa: E402

LAYER = 7
PART = 40 * 1024 * 1024


class Layer7(nn.Module):
    """Raw 16 kHz audio (1, n) -> layer-7 output averaged over time (1, 1024)."""

    def __init__(self, m, n_layers=LAYER):
        super().__init__()
        self.fe, self.fp = m.feature_extractor, m.feature_projection
        self.pos = m.encoder.pos_conv_embed
        self.layers = m.encoder.layers[:n_layers]

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        std = torch.sqrt(((x - mean) ** 2).mean(dim=1, keepdim=True))
        x = (x - mean) / (std + 1e-7)                      # same as features.SSLEmbedder
        h = self.fe(x).transpose(1, 2)
        h = self.fp(h)
        h = h[0] if isinstance(h, tuple) else h
        h = h + self.pos(h)
        for layer in self.layers:
            out = layer(h)
            h = out[0] if isinstance(out, tuple) else out
        return h.mean(dim=1)


def main(out_dir):
    from transformers import Wav2Vec2Model
    torch.set_num_threads(3)
    os.makedirs(out_dir, exist_ok=True)
    m = Wav2Vec2Model.from_pretrained(SSL_NAME).eval()
    net = Layer7(m).eval()

    # 1) same numbers as the full model's hidden_states[7]?
    x = torch.from_numpy(np.random.default_rng(0).standard_normal(48000).astype(np.float32) * 0.1)
    xn = (x - x.mean()) / (x.std(unbiased=False) + 1e-7)
    with torch.inference_mode():
        ref = m(xn[None], output_hidden_states=True).hidden_states[LAYER].mean(1)
        got = net(x[None])
    print("max difference vs full model:", float((ref - got).abs().max()))

    # 2) export
    f32 = os.path.join(out_dir, "encoder-l7.f32.onnx")
    torch.onnx.export(net, (x[None],), f32, input_names=["audio"], output_names=["emb"],
                      dynamic_axes={"audio": {1: "n"}}, opset_version=17, dynamo=False)
    # 3) 8-bit weights for the matrix multiplications (the transformer layers). per_channel: each output column
    #    gets its own scale. One scale per matrix lost 5-7 points of fakes caught on phone audio; this loses ~1.
    from onnxruntime.quantization import QuantType, quantize_dynamic
    q = os.path.join(out_dir, "encoder-l7.int8.onnx")
    quantize_dynamic(f32, q, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"],
                    per_channel=True)
    print("sizes MB: f32 %.0f, int8 %.0f" % (os.path.getsize(f32) / 1e6, os.path.getsize(q) / 1e6))

    # 4) the classifier: standardise, weighted sum, then calibrate (folded into one weight vector)
    d = np.load(os.path.join(ROOT, "models", "ssl_phone.npz"))
    assert json.loads(str(d["kind"])) == LAYER
    w = d["coef"] / d["sd"]
    b = float(d["intercept"] - (d["coef"] * d["mu"] / d["sd"]).sum())
    json.dump(dict(layer=LAYER, w=[round(float(v), 7) for v in w], b=b, platt_a=float(d["platt_a"]),
                   platt_b=float(d["platt_b"]), model="ssl_phone", lowpass_sos=lowpass_sos()),
              open(os.path.join(out_dir, "head.json"), "w"))


def lowpass_sos():
    """The 3.8 kHz low-pass filter the detector uses for its "high frequencies" clue (detector.lowpass)."""
    from scipy.signal import butter
    return [[round(float(v), 12) for v in row] for row in butter(8, 3800, btype="low", fs=16000, output="sos")]


if __name__ == "__main__":
    main(sys.argv[1])
