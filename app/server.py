"""Voice Guard web app.

    .venv/Scripts/python -m app.server        then open http://127.0.0.1:8765

Clips are checked in memory on this computer and never saved.
"""
import json
import os
import sys

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from voiceguard.audio import decode_with_ffmpeg, load  # noqa: E402
from voiceguard.detector import Detector  # noqa: E402

STATIC = os.path.join(os.path.dirname(__file__), "static")
MAX_BYTES = 25 * 1024 * 1024
MAX_SECONDS = 60

app = FastAPI(title="Voice Guard")
detector = None


def get_detector():
    global detector
    if detector is None:
        detector = Detector(os.environ.get("VG_MODEL", "ssl_phone"))
    return detector


@app.post("/api/check")
async def check(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "That file is too big (limit 25 MB).")
    try:
        x = decode_with_ffmpeg(data)
    except Exception:
        raise HTTPException(400, "Could not read that file as audio. Try WAV, MP3, M4A, OGG or FLAC.")
    if len(x) < 16000 * 0.5:
        raise HTTPException(400, "That clip is too short. Please use at least one second of speech.")
    x = x[: 16000 * MAX_SECONDS]
    r = get_detector().check(x)
    r["trimmed_to_60s"] = len(x) >= 16000 * MAX_SECONDS
    return JSONResponse(r)


@app.post("/api/sample/{sid}")
def check_sample(sid: str):
    samples = json.load(open(os.path.join(STATIC, "samples", "samples.json")))
    s = next((s for s in samples if s["id"] == sid), None)
    if s is None:
        raise HTTPException(404, "No such sample")
    x = load(os.path.join(STATIC, "samples", s["file"]))
    r = get_detector().check(x)
    r["truth"] = s["truth"]
    r["truth_detail"] = s["detail"]
    return JSONResponse(r)


@app.get("/api/summary")
def summary():
    p = os.path.join(ROOT, "results", "summary.json")
    if not os.path.exists(p):
        return JSONResponse({})
    return JSONResponse(json.load(open(p)))


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


app.mount("/", StaticFiles(directory=STATIC), name="static")

if __name__ == "__main__":
    get_detector()  # load the model before the first visitor
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8765)))
