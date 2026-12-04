"""Data loader: any mix of photos / videos / audio files -> model-ready features.

Output uses the notebook's array names so it drops straight into the models:
  X_face  (n, 46)       OpenFace clip means           (logistic regression)
  X_voice (n, 74)       COVAREP clip means            (logistic regression)
  S_face  (n, 50, 46)   OpenFace 50-slice sequences   (LSTM)
  S_voice (n, 50, 74)   COVAREP 50-slice sequences    (LSTM)
  has_face, has_voice   which rows actually have that modality (missing rows are zeros)
  source, kind, start, end   where each row came from

CLI:
  python -m ehaa.prepare clip1.mp4 photo.jpg talk.wav --segment 0 --out features.npz
"""
import argparse
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import extractors as ex
from .features import AUDIO_DIM, FACE_DIM, T, audio_clip, face_clip


@dataclass
class Sample:
    file: str
    kind: str
    start: float
    end: float
    face_mean: np.ndarray = None
    face_seq: np.ndarray = None
    audio_mean: np.ndarray = None
    audio_seq: np.ndarray = None


def _windows(total, seg):
    """[(s, e)] covering 0..total. seg <= 0 -> one window for the whole file."""
    if not seg or seg <= 0 or total <= seg:
        return [(0.0, total)]
    out, s = [], 0.0
    while s < total:
        e = min(s + seg, total)
        if e - s >= min(1.0, seg) or not out:  # drop a tiny tail (<1 s)
            out.append((s, e))
        s += seg
    return out


def prepare(paths, segment_seconds=0.0, work_dir=None, log=print):
    """Extract features for every file. Returns a list of Sample (one per clip/segment)."""
    tmp = Path(work_dir or tempfile.mkdtemp(prefix="ehaa_"))
    (tmp / "in").mkdir(parents=True, exist_ok=True)
    (tmp / "openface").mkdir(exist_ok=True)
    (tmp / "wav").mkdir(exist_ok=True)

    # Copy inputs under unique, shell/Octave-safe names.
    items = []  # (original path, kind, local path)
    for i, p in enumerate(paths):
        p = Path(p)
        kind = ex.kind_of(p)
        if kind is None:
            log(f"skipping {p.name}: unsupported file type")
            continue
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", p.stem)[:40]
        local = tmp / "in" / f"{i:03d}_{safe}{p.suffix.lower()}"
        shutil.copy(p, local)
        items.append((str(p), kind, local))

    images = [l for _, k, l in items if k == "image"]
    videos = [l for _, k, l in items if k == "video"]

    # Audio track -> 16 kHz mono wav (videos with sound + audio files).
    for _, k, l in items:
        if k == "audio" or (k == "video" and ex.has_audio(l)):
            ex.to_wav(l, tmp / "wav" / f"{l.stem}.wav")

    log(f"OpenFace: {len(videos)} video(s), {len(images)} image(s)")
    face_v = ex.openface_videos(videos, tmp / "openface")
    face_i = ex.openface_images(images, tmp / "openface")
    n_wav = len(list((tmp / "wav").glob("*.wav")))
    log(f"COVAREP: {n_wav} audio track(s)")
    voice = ex.covarep(tmp / "wav", log=log)

    samples = []
    for orig, kind, local in items:
        name = Path(orig).name
        if kind == "image":
            f = face_i.get(local)
            s = Sample(name, kind, 0.0, 0.0)
            if f is not None:
                s.face_mean = f.astype(np.float32)
                s.face_seq = np.tile(f, (T, 1)).astype(np.float32)
            samples.append(s)
            continue

        fv = face_v.get(local)
        av = voice.get(local.stem)
        ends = [ex.duration(local) or 0.0]
        if fv is not None and len(fv[1]):
            ends.append(fv[1].max() + 1e-3)
        if av is not None and len(av[2]):
            ends.append(av[2].max())
        total = max(ends)
        for s0, e0 in _windows(total, segment_seconds):
            s = Sample(name, kind, round(s0, 2), round(e0, 2))
            if fv is not None:
                s.face_mean, s.face_seq = face_clip(*fv, s0, e0)
            if av is not None:
                s.audio_mean, s.audio_seq = audio_clip(*av, s0, e0)
            samples.append(s)
    return samples


def prepare_clip(video=None, audio=None, max_seconds=None, work_dir=None, log=print):
    """One clip for the web demo: a video (or photo) for the face and/or an audio file for the voice.

    If no audio file is given, the video's own soundtrack is used. Only the first max_seconds
    of each file are used. Returns to_arrays() output with a single row.
    """
    tmp = Path(work_dir or tempfile.mkdtemp(prefix="ehaa_"))
    for d in ("in", "openface", "wav"):
        (tmp / d).mkdir(parents=True, exist_ok=True)
    s = Sample(" + ".join(Path(p).name for p in (video, audio) if p), "clip", 0.0, 0.0)
    fv = av = None

    voice_src = audio
    if video:
        kind = ex.kind_of(video)
        if kind not in ("video", "image"):
            raise ValueError(f"{Path(video).name} is not a video or image")
        local = tmp / "in" / f"face{Path(video).suffix.lower()}"
        if kind == "video" and max_seconds:
            ex.trim(video, local, max_seconds)
        else:
            shutil.copy(video, local)
        log("Extracting face features (OpenFace)")
        if kind == "image":
            f = ex.openface_images([local], tmp / "openface")[local]
            if f is not None:
                s.face_mean, s.face_seq = f.astype(np.float32), np.tile(f, (T, 1)).astype(np.float32)
        else:
            fv = ex.openface_videos([local], tmp / "openface")[local]
            if voice_src is None and ex.has_audio(local):
                voice_src = local
    if voice_src:
        if ex.kind_of(voice_src) not in ("audio", "video"):
            raise ValueError(f"{Path(voice_src).name} is not an audio or video file")
        ex.to_wav(voice_src, tmp / "wav" / "voice.wav", max_seconds)
        log("Extracting voice features (COVAREP), the slow part")
        av = ex.covarep(tmp / "wav", log=log).get("voice")

    # The whole upload is one clip, from 0 to the end of the longest track.
    ends = [1e-3]
    if fv is not None and len(fv[1]):
        ends.append(fv[1].max() + 1e-3)
    if av is not None and len(av[2]):
        ends.append(av[2].max())
    s.end = total = max(ends)
    if fv is not None:
        s.face_mean, s.face_seq = face_clip(*fv, 0.0, total)
    if av is not None:
        s.audio_mean, s.audio_seq = audio_clip(*av, 0.0, total)
    return to_arrays([s])


def to_arrays(samples):
    """List of Sample -> dict of stacked arrays (missing modality = zeros + mask False)."""
    n = len(samples)
    out = {
        "X_face": np.zeros((n, FACE_DIM), np.float32), "X_voice": np.zeros((n, AUDIO_DIM), np.float32),
        "S_face": np.zeros((n, T, FACE_DIM), np.float32), "S_voice": np.zeros((n, T, AUDIO_DIM), np.float32),
        "has_face": np.zeros(n, bool), "has_voice": np.zeros(n, bool),
        "source": np.array([s.file for s in samples]), "kind": np.array([s.kind for s in samples]),
        "start": np.array([s.start for s in samples]), "end": np.array([s.end for s in samples]),
    }
    for i, s in enumerate(samples):
        if s.face_mean is not None:
            out["X_face"][i], out["S_face"][i], out["has_face"][i] = s.face_mean, s.face_seq, True
        if s.audio_mean is not None:
            out["X_voice"][i], out["S_voice"][i], out["has_voice"][i] = s.audio_mean, s.audio_seq, True
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--segment", type=float, default=0.0,
                    help="split videos/audio into windows of this many seconds (0 = whole file)")
    ap.add_argument("--out", default="features.npz")
    a = ap.parse_args()
    arrays = to_arrays(prepare(a.files, a.segment))
    np.savez(a.out, **arrays)
    print(f"saved {len(arrays['source'])} rows to {a.out} "
          f"({arrays['has_face'].sum()} with face, {arrays['has_voice'].sum()} with voice)")


if __name__ == "__main__":
    main()
