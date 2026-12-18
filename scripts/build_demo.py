"""Build the online demo: the same web page, but the model runs in the visitor's browser (no server).

    python scripts/build_demo.py OUT_DIR MODEL_DIR

MODEL_DIR holds encoder-l7.int8.onnx and head.json from scripts/export_web_model.py
(the GitHub workflow downloads them from the repo's "web-model-v1" release).
Only uses the standard library, so the GitHub workflow needs nothing installed.
"""
import json
import os
import shutil
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
PART = 40 * 1024 * 1024  # keep each file well under GitHub's 100 MB limit


def main(out, model_dir):
    if os.path.exists(out):
        shutil.rmtree(out)
    shutil.copytree(os.path.join(ROOT, "app", "static"), out)
    page = os.path.join(out, "index.html")
    html = open(page, encoding="utf-8").read()
    assert html.count('<html lang="en">') == 1
    open(page, "w", encoding="utf-8").write(html.replace('<html lang="en">', '<html lang="en" data-mode="browser">'))
    shutil.copy(os.path.join(ROOT, "results", "summary.json"), os.path.join(out, "summary.json"))

    dst = os.path.join(out, "model")
    os.makedirs(dst)
    shutil.copy(os.path.join(model_dir, "head.json"), dst)
    data = open(os.path.join(model_dir, "encoder-l7.int8.onnx"), "rb").read()
    parts = []
    for i in range(0, len(data), PART):
        name = f"encoder-l7.int8.part{len(parts)}"
        open(os.path.join(dst, name), "wb").write(data[i:i + PART])
        parts.append(name)
    json.dump(dict(bytes=len(data), parts=parts), open(os.path.join(dst, "manifest.json"), "w"))
    open(os.path.join(out, ".nojekyll"), "w").close()
    print(f"built {out}: model {len(data) / 1e6:.0f} MB in {len(parts)} parts")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
