"""Thin wrappers around the external tools: ffmpeg, OpenFace, COVAREP.

Tool locations come from environment variables (defaults match scripts/setup_tools.sh):
  OPENFACE_BIN    folder with FeatureExtraction + FaceLandmarkImg  (./tools/OpenFace/build/bin)
  COVAREP_DIR     COVAREP checkout                                  (./tools/covarep)
  COVAREP_RUNNER  "octave" or "matlab"                              (octave)
  OCTAVE_CLI      octave-cli to use          (on PATH, else the "ehaa-tools" conda env)
"""
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io

from .features import AUDIO_DIM, COVAREP_STEP, FACE_COLS, clean

ROOT = Path(__file__).resolve().parent.parent
OPENFACE_BIN = Path(os.environ.get("OPENFACE_BIN", ROOT / "tools/OpenFace/build/bin"))
COVAREP_DIR = Path(os.environ.get("COVAREP_DIR", ROOT / "tools/covarep"))
COVAREP_RUNNER = os.environ.get("COVAREP_RUNNER", "octave")


def _find_octave():
    if os.environ.get("OCTAVE_CLI"):
        return Path(os.environ["OCTAVE_CLI"])
    if shutil.which("octave-cli"):
        return Path(shutil.which("octave-cli"))
    for base in (os.environ.get("CONDA_EXE", ""), str(Path.home() / "miniforge3/bin/conda")):
        cand = Path(base).resolve().parent.parent / "envs/ehaa-tools/bin/octave-cli" if base else None
        if cand and cand.exists():
            return cand
    return None


OCTAVE_CLI = _find_octave()

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".flv", ".wmv"}
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma", ".opus"}


def kind_of(path):
    ext = Path(path).suffix.lower()
    if ext in IMAGE_EXT:
        return "image"
    if ext in VIDEO_EXT:
        return "video"
    if ext in AUDIO_EXT:
        return "audio"
    return None


def _run(cmd, what, cwd=None, env=None):
    p = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True,
                       env=None if env is None else {**os.environ, **env})
    if p.returncode != 0:
        raise RuntimeError(f"{what} failed (exit {p.returncode}):\n{(p.stdout + p.stderr)[-3000:]}")
    return p.stdout + p.stderr


# ---------------------------------------------------------------- ffmpeg
def has_audio(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a",
                          "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True).stdout
    return bool(out.strip())


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    try:
        return float(out.strip())
    except ValueError:
        return None


def to_wav(src, dst, max_seconds=None):
    """Mono 16 kHz wav: COVAREP is developed and tested on 16 kHz speech."""
    limit = ["-t", str(max_seconds)] if max_seconds else []
    _run(["ffmpeg", "-y", "-v", "error", "-i", src, *limit, "-vn", "-ac", "1", "-ar", "16000", dst], "ffmpeg")
    return dst


def trim(src, dst, max_seconds):
    """First max_seconds of a video, without re-encoding."""
    _run(["ffmpeg", "-y", "-v", "error", "-i", src, "-t", str(max_seconds), "-c", "copy", dst], "ffmpeg")
    return dst


# ---------------------------------------------------------------- OpenFace
def _read_openface_csv(csv):
    df = pd.read_csv(csv, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in FACE_COLS if c not in df.columns]
    if missing:
        raise RuntimeError(f"OpenFace output {csv} is missing columns {missing[:5]}...")
    return df


def openface_videos(videos, out_dir):
    """Run FeatureExtraction on videos.

    Returns {video: (feats (n,46), times (n,), success (n,))}.
    """
    out_dir = Path(out_dir)
    if not videos:
        return {}
    cmd = [OPENFACE_BIN / "FeatureExtraction", "-out_dir", out_dir, "-aus", "-pose", "-gaze"]
    for v in videos:
        cmd += ["-f", v]
    _run(cmd, "OpenFace FeatureExtraction", cwd=OPENFACE_BIN)
    res = {}
    for v in videos:
        df = _read_openface_csv(out_dir / f"{Path(v).stem}.csv")
        res[v] = (clean(df[FACE_COLS].values), df["timestamp"].values.astype(float),
                  df["success"].values.astype(int))
    return res


def openface_images(images, out_dir):
    """Run FaceLandmarkImg on still images.

    Returns {image: feats (46,) of the most confident face, or None if no face}.
    """
    out_dir = Path(out_dir)
    if not images:
        return {}
    cmd = [OPENFACE_BIN / "FaceLandmarkImg", "-out_dir", out_dir, "-aus", "-pose", "-gaze"]
    for im in images:
        cmd += ["-f", im]
    _run(cmd, "OpenFace FaceLandmarkImg", cwd=OPENFACE_BIN)
    res = {}
    for im in images:
        csv = out_dir / f"{Path(im).stem}.csv"
        if not csv.exists():
            res[im] = None
            continue
        df = _read_openface_csv(csv)
        if "success" in df.columns:
            df = df[df["success"] == 1]
        if df.empty:
            res[im] = None
            continue
        best = df.sort_values("confidence", ascending=False).iloc[0]
        res[im] = clean(best[FACE_COLS].values.astype(float)[None])[0]
    return res


# ---------------------------------------------------------------- COVAREP
_COVAREP_SCRIPT = """
addpath('{covarep}');
startup;                         % COVAREP's own path setup (+ pkg load signal/tsa on Octave)
if exist('OCTAVE_VERSION', 'builtin')
  save_default_options('-v7');   % so scipy can read the .mat
  % startup.m can't read Octave's version and keeps MATLAB<2015 shims (wavread-based audioread)
  rmpath(genpath(fullfile('{covarep}', 'external', 'backcompatibility_2015')));
  addpath('{shims}');            % MATLAB-compatible findpeaks/getReport; must come after startup
end
COVAREP_feature_extraction('{wav_dir}', {step});
"""


def _covarep_one(wav):
    """Run COVAREP_feature_extraction.m on a folder holding just this one wav."""
    code = _COVAREP_SCRIPT.format(shims=str(Path(__file__).parent / "octave_shims"),
                                  covarep=str(COVAREP_DIR.resolve()).replace("'", "''"),
                                  wav_dir=str(wav.parent).replace("'", "''"), step=COVAREP_STEP)
    if COVAREP_RUNNER == "matlab":
        cmd, env = ["matlab", "-batch", code], {}
    else:
        if OCTAVE_CLI is None:
            raise RuntimeError("octave-cli not found; run scripts/setup_tools.sh or set OCTAVE_CLI")
        cmd = [OCTAVE_CLI, "--no-gui", "--quiet", "--eval", code]
        # conda's Octave needs OCTAVE_HOME (normally set by `conda activate`)
        env = {"OCTAVE_HOME": str(OCTAVE_CLI.resolve().parent.parent)}
    # COVAREP works on tiny matrices; multi-threaded BLAS only adds overhead (~10x slower).
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    log = _run(cmd, "COVAREP", env=env)
    mat = wav.with_suffix(".mat")
    if not mat.exists():
        errs = [l for l in log.splitlines() if "error occurred" in l.lower()]
        raise RuntimeError(f"COVAREP failed on {wav.name}: {errs[-1] if errs else log[-1500:]}")
    feats = clean(scipy.io.loadmat(mat)["features"])
    if feats.ndim != 2 or feats.shape[1] != AUDIO_DIM:
        raise RuntimeError(f"COVAREP output for {wav.name} has shape {feats.shape}, expected (n, 74)")
    starts = np.arange(len(feats)) * COVAREP_STEP
    return feats, starts, starts + COVAREP_STEP


def covarep(wav_dir, log=print):
    """COVAREP on every .wav in wav_dir, one Octave/MATLAB process per file, in parallel.

    Returns {wav_stem: (feats (n,74), starts (n,), ends (n,))}; files that fail are left out.
    """
    from concurrent.futures import ThreadPoolExecutor

    wavs = []
    for w in sorted(Path(wav_dir).resolve().glob("*.wav")):
        (w.parent / w.stem).mkdir(exist_ok=True)
        wavs.append(w.rename(w.parent / w.stem / w.name))
    res = {}
    with ThreadPoolExecutor(max_workers=max(1, min(len(wavs), os.cpu_count() or 1))) as pool:
        for w, fut in [(w, pool.submit(_covarep_one, w)) for w in wavs]:
            try:
                res[w.stem] = fut.result()
            except Exception as e:
                log(f"voice skipped for {w.stem}: {e}")
    return res


def check_tools():
    """Human-readable status of each external tool."""
    status = {
        "ffmpeg": bool(shutil.which("ffmpeg") and shutil.which("ffprobe")),
        "OpenFace (videos)": (OPENFACE_BIN / "FeatureExtraction").exists(),
        "OpenFace (images)": (OPENFACE_BIN / "FaceLandmarkImg").exists(),
        "COVAREP": (COVAREP_DIR / "feature_extraction/COVAREP_feature_extraction.m").exists()
                   and bool(shutil.which("matlab") if COVAREP_RUNNER == "matlab" else OCTAVE_CLI),
    }
    return status
