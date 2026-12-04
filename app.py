"""Eha'a web demo: upload a video and/or audio -> OpenFace + COVAREP features -> emotion.

Run locally:  ./run_app.sh            (http://localhost:7860)
Settings (environment variables):
  MAX_SECONDS    only the first N seconds of each upload are analysed   (default 30)
  MAX_UPLOAD_MB  per-file upload limit                                  (default 100)
  WORKERS        jobs processed at the same time                        (default 1)
"""
import os
import shutil
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ehaa.extractors import check_tools, kind_of
from ehaa.features import AUDIO_COLS, CLASSES, FACE_COLS
from ehaa.model_socket import ModelSocket
from ehaa.prepare import prepare_clip

ROOT = Path(__file__).resolve().parent
MAX_SECONDS = float(os.environ.get("MAX_SECONDS", 30))
MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", 100))

socket = ModelSocket(os.environ.get("EHAA_MODELS_DIR", ROOT / "models"))
pool = ThreadPoolExecutor(max_workers=int(os.environ.get("WORKERS", 1)))
jobs, jobs_lock = {}, threading.Lock()

app = FastAPI(title="Eha'a")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

NAMES = {"face": "Face only", "voice": "Voice only", "late": "Face + voice", "early": "Face + voice (early fusion)"}


@app.get("/")
def index():
    return FileResponse(ROOT / "static/index.html")


@app.get("/api/health")
def health():
    return {"tools": check_tools(), "models": [m.name for m in socket.models], "errors": socket.errors,
            "max_seconds": MAX_SECONDS}


def _save(upload, folder, allowed):
    if upload is None or not upload.filename:
        return None
    name = Path(upload.filename).name
    if kind_of(name) not in allowed:
        raise HTTPException(400, f"{name}: unsupported file type")
    dst = folder / f"{len(list(folder.iterdir()))}{Path(name).suffix.lower()}"
    size, limit = 0, MAX_UPLOAD_MB * 2**20
    with open(dst, "wb") as out:
        while chunk := upload.file.read(2**20):
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, f"{name} is larger than {MAX_UPLOAD_MB:.0f} MB")
            out.write(chunk)
    return dst


def _run_job(job_id, video, audio, folder):
    job = jobs[job_id]

    def step(msg):
        job["step"] = msg

    try:
        job["status"] = "running"
        arrays = prepare_clip(video, audio, MAX_SECONDS, work_dir=folder / "work", log=step)
        if not (arrays["has_face"][0] or arrays["has_voice"][0]):
            raise RuntimeError("No face was found and there was no usable audio.")
        step("Running the model")
        results, (used, final) = socket.predict(arrays)
        if not used[0]:
            raise RuntimeError("No model could use these inputs.")
        breakdown = []
        for label, probs in results.items():
            if not np.isnan(probs[0]).any():
                family, modality = label.split(" ", 1)
                name = NAMES.get(modality, modality) + (" (LSTM)" if family == "lstm" else "")
                breakdown.append({"name": name, "probs": dict(zip(CLASSES, probs[0].round(4).tolist()))})
        p = final[0]
        job["result"] = {
            "prediction": CLASSES[int(p.argmax())],
            "probs": dict(zip(CLASSES, p.round(4).tolist())),
            "model": NAMES.get(used[0].split(" ", 1)[1], used[0]),
            "breakdown": breakdown,
            "has_face": bool(arrays["has_face"][0]),
            "has_voice": bool(arrays["has_voice"][0]),
            "seconds_analysed": round(float(arrays["end"][0]), 1),
            "features": {
                "face": dict(zip(FACE_COLS, arrays["X_face"][0].tolist())) if arrays["has_face"][0] else None,
                "voice": dict(zip(AUDIO_COLS, arrays["X_voice"][0].tolist())) if arrays["has_voice"][0] else None,
            },
        }
        job["status"] = "done"
    except Exception as e:
        job["status"], job["error"] = "error", str(e).strip().splitlines()[-1][:500] or "Processing failed."
    finally:
        job["finished"] = time.time()
        shutil.rmtree(folder, ignore_errors=True)


@app.post("/api/jobs")
def create_job(video: UploadFile = File(None), audio: UploadFile = File(None)):
    if not socket.models:
        raise HTTPException(503, "No model is loaded on the server.")
    folder = Path(tempfile.mkdtemp(prefix="ehaa_job_"))
    try:
        v = _save(video, folder, ("video", "image"))
        a = _save(audio, folder, ("audio", "video"))
    except HTTPException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    if not v and not a:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(400, "Upload a video, an audio file, or both.")

    job_id = uuid.uuid4().hex
    with jobs_lock:  # forget jobs older than an hour
        for k in [k for k, j in jobs.items() if j.get("finished", time.time()) < time.time() - 3600]:
            del jobs[k]
        jobs[job_id] = {"status": "queued", "step": "Waiting in queue", "created": time.time()}
    pool.submit(_run_job, job_id, v, a, folder)
    return {"id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job")
    out = {k: job[k] for k in ("status", "step", "result", "error") if k in job}
    if job["status"] == "queued":
        out["ahead"] = sum(1 for j in jobs.values() if j["status"] in ("queued", "running")
                           and j["created"] < job["created"])
    return out


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
