"""Check the demo's feature pipeline against CMU-MOSEI on a video that is still on YouTube.

For one MOSEI video this
  1. downloads it (yt-dlp) and runs the demo's own OpenFace + COVAREP extraction,
  2. reads that video's frames from the MOSEI .csd files on Hugging Face (only that video,
     via HTTP range reads; no 28 GB download),
  3. compares the two:
       a. frame level: per-column correlation, plus a COVAREP column-order test - for each of
          our 74 columns, which MOSEI column does it correlate with best? (should be itself)
       b. clip means (what the model sees), in units of the model's training std
          (StandardScaler.scale_), so "0.1" means 0.1 training standard deviations
       c. model predictions on MOSEI's features vs ours, next to the true label

Usage:
  python scripts/validate_mosei.py                     # first available video from a fixed list
  python scripts/validate_mosei.py --video TBCjKGYBNIo --clips 6
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ehaa import extractors as ex  # noqa: E402
from ehaa.features import AUDIO_COLS, CLASSES, FACE_COLS, audio_clip, clean, face_clip  # noqa: E402

REPO = "reeha-parkar/cmu-mosei-comp-seq"
CANDIDATES = ["TBCjKGYBNIo", "OKSx1zxHGpQ", "MoQmPA7Q07Q", "juI9KoLA87A", "dSax_7klbfE"]
EMOTIONS = ["happy", "sad", "anger", "surprise", "disgust", "fear"]  # label file column order


# ------------------------------------------------------------------ MOSEI side
def _names(group):
    raw = group["metadata"]["dimension names"][:]
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in raw]
    return json.loads(names[0]) if len(names) == 1 else names


def mosei_read(csd, vid):
    """(features, intervals, column names) for one video, read remotely."""
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    with fs.open(f"datasets/{REPO}/data/{csd}", block_size=2**20) as fh, h5py.File(fh, "r") as h:
        g = h[list(h.keys())[0]]
        return g["data"][vid]["features"][:], g["data"][vid]["intervals"][:], _names(g)


def mosei_labels(vid):
    """[(start, end, label)] with the notebook's labelling (argmax, neutral, ties dropped)."""
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(REPO, "data/CMU_MOSEI_Labels.csd", repo_type="dataset")
    with h5py.File(p, "r") as h:
        d = h[list(h.keys())[0]]["data"][vid]
        feats, ints = d["features"][:], d["intervals"][:]
    out = []
    for lab, (s, e) in zip(feats, ints):
        emo = lab[1:7]
        top = emo.max()
        if top > 0 and (emo == top).sum() > 1:
            continue  # tie -> dropped in the notebook
        out.append((float(s), float(e), "neutral" if top == 0 else EMOTIONS[int(emo.argmax())]))
    return sorted(out)


# ------------------------------------------------------------------ helpers
def download(vid, dst):
    import yt_dlp
    opts = {"quiet": True, "no_warnings": True, "outtmpl": str(dst / f"{vid}.%(ext)s"),
            "format": "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]/b",
            "merge_output_format": "mp4"}
    with yt_dlp.YoutubeDL(opts) as y:
        y.download([f"https://www.youtube.com/watch?v={vid}"])
    return next(dst.glob(f"{vid}.*"))


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


def best_lag(t_ours, f_ours, t_mosei, f_mosei, max_lag=3.0, step=0.04):
    """Time shift (s) between the two face tracks, from a few robust columns."""
    cols = [FACE_COLS.index(c) for c in ("pose_Rx", "pose_Ry", "gaze_angle_x", "AU45_r")]
    grid = np.arange(max(t_ours.min(), t_mosei.min()) + max_lag,
                     min(t_ours.max(), t_mosei.max()) - max_lag, step)
    best = (np.nan, 0.0)
    for lag in np.arange(-max_lag, max_lag + step / 2, step):
        r = np.nanmean([corr(np.interp(grid + lag, t_ours, f_ours[:, c]),
                             np.interp(grid, t_mosei, f_mosei[:, c])) for c in cols])
        if np.isnan(best[0]) or r > best[0]:
            best = (r, float(lag))
    return best[1], best[0]


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", help="MOSEI video id (default: first one still on YouTube)")
    ap.add_argument("--clips", type=int, default=6, help="labelled clips to compare (COVAREP is slow)")
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--work", default=None, help="working folder (default: temp)")
    a = ap.parse_args()
    work = Path(a.work or tempfile.mkdtemp(prefix="mosei_check_"))
    work.mkdir(parents=True, exist_ok=True)

    # 1. video
    video = None
    for vid in ([a.video] if a.video else CANDIDATES):
        try:
            print(f"downloading {vid} ...", flush=True)
            video = download(vid, work)
            break
        except Exception as e:
            print(f"  not available: {str(e).splitlines()[0][:100]}")
    if video is None:
        sys.exit("no candidate video could be downloaded")
    labels = mosei_labels(vid)[: a.clips]
    print(f"video {vid}: comparing {len(labels)} labelled clips")

    # 2. MOSEI features for this video
    print("reading MOSEI OpenFace2 + COVAREP for this video ...", flush=True)
    of_raw, of_int, of_names = mosei_read("CMU_MOSEI_OpenFace2.csd", vid)
    cv_raw, cv_int, cv_names = mosei_read("CMU_MOSEI_COVAREP.csd", vid)
    assert cv_names == AUDIO_COLS, f"MOSEI COVAREP column names differ: {cv_names}"
    m_face = clean(of_raw[:, [of_names.index(c) for c in FACE_COLS]])
    m_ftime, m_succ = of_int[:, 0], of_raw[:, of_names.index("success")].astype(int)
    m_voice, m_vs, m_ve = clean(cv_raw), cv_int[:, 0], cv_int[:, 1]

    # 3. our extraction (same functions the app uses)
    print("running OpenFace ...", flush=True)
    o_face, o_ftime, o_succ = ex.openface_videos([video], work / "openface")[video]
    # One continuous stretch from 0 s, like MOSEI (whole videos) and the app (whole uploads):
    # COVAREP's creak detector normalises over the whole recording, so cutting clips out first
    # changes its values (measured: 2 training SDs off vs 0.05 with context).
    span = max(e for _, e, _ in labels) + 1.0
    print(f"running COVAREP on the first {span:.0f} s of audio (slow: ~5-7 s CPU per s) ...", flush=True)
    wav_dir = work / "wav"
    wav_dir.mkdir(exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-t", f"{span:.3f}", "-vn", "-ac", "1",
                    "-ar", "16000", str(wav_dir / "span.wav")], check=True)
    cv = ex.covarep(wav_dir).get("span")
    if cv is None:
        sys.exit("COVAREP failed")

    lag, r_lag = best_lag(o_ftime[o_succ == 1], o_face[o_succ == 1], m_ftime[m_succ == 1], m_face[m_succ == 1])
    print(f"\nface-track time offset ours vs MOSEI: {lag:+.2f} s (mean r={r_lag:.2f}); applied to both modalities")
    o_ftime = o_ftime - lag

    # ---- a. frame level
    ok_m = m_succ == 1
    grid = m_ftime[ok_m]
    ok_o = o_succ == 1
    face_r = {c: corr(np.interp(grid, o_ftime[ok_o], o_face[ok_o, i]), m_face[ok_m, i])
              for i, c in enumerate(FACE_COLS)}

    o_voice, o_vs, o_ve = cv[0], cv[1] - lag, cv[2] - lag
    o_rows, m_rows = [], []
    for s, e, _ in labels:
        f, st = o_voice, o_vs
        inside = (m_vs >= s) & (m_ve <= e)
        idx = np.clip(np.searchsorted(st, m_vs[inside]), 0, len(st) - 1)
        o_rows.append(f[idx])
        m_rows.append(m_voice[inside])
    O, M = np.vstack(o_rows), np.vstack(m_rows)
    C = np.array([[corr(O[:, i], M[:, j]) for j in range(74)] for i in range(74)])
    diag = np.diag(C)
    own_best = [i for i in range(74) if not np.isnan(diag[i]) and np.nanargmax(np.abs(C[i])) == i]
    testable = [i for i in range(74) if not np.isnan(diag[i])]

    print("\n== a. frame-level agreement (Pearson r, ours vs MOSEI) ==")
    groups = {"gaze": FACE_COLS[:8], "pose_R": FACE_COLS[8:11], "AU_r": FACE_COLS[11:28], "AU_c": FACE_COLS[28:]}
    for g, cols in groups.items():
        print(f"  face {g:7s} median r = {np.nanmedian([face_r[c] for c in cols]):.2f}")
    vgroups = {"F0..creak": range(0, 11), "MCEP": range(11, 36), "HMPDM": range(36, 61), "HMPDD": range(61, 74)}
    for g, ix in vgroups.items():
        print(f"  voice {g:10s} median r = {np.nanmedian(diag[list(ix)]):.2f}")
    print(f"  COVAREP column order: {len(own_best)}/{len(testable)} columns correlate best with the "
          f"MOSEI column of the same name")
    wrong = [(AUDIO_COLS[i], AUDIO_COLS[int(np.nanargmax(np.abs(C[i])))], round(diag[i], 2))
             for i in testable if i not in own_best]
    if wrong:
        print("  best match elsewhere (ours -> MOSEI, own r):", wrong[:12])
    const = [AUDIO_COLS[i] for i in range(74) if np.isnan(diag[i])]
    if const:
        print("  constant in one of the two (no r):", const)

    # ---- b. clip means in training-std units, c. predictions
    models = {m: joblib.load(Path(a.models) / f"{m}_model.joblib") for m in ("face", "voice")}
    z = {"face": [], "voice": []}
    print("\n== b/c. per clip: |difference| in training SDs (median / max) and predictions ==")
    print(f"  {'clip':>13} {'label':8} | {'face z':>11} {'voice z':>11} | {'pred MOSEI feats':16} {'pred our feats':16}")
    agree = 0
    for k, (s, e, lab) in enumerate(labels):
        mf, _ = face_clip(m_face, m_ftime, m_succ, s, e)
        of, _ = face_clip(o_face, o_ftime, o_succ, s, e)
        mv, _ = audio_clip(m_voice, m_vs, m_ve, s, e)
        ov, _ = audio_clip(o_voice, o_vs, o_ve, s, e)
        preds, cells = {}, []
        for name, mvec, ovec in (("face", mf, of), ("voice", mv, ov)):
            if mvec is None or ovec is None:
                cells.append(f"{'n/a':>11}")
                continue
            sc = models[name][0]
            dz = np.abs((ovec - mvec) / sc.scale_)
            z[name].append(dz)
            cells.append(f"{np.median(dz):5.2f}/{dz.max():5.1f}")
            for side, vec in (("mosei", mvec), ("ours", ovec)):
                preds.setdefault(side, []).append(models[name].predict_proba(vec[None])[0])
        pm = CLASSES[int(np.mean(preds["mosei"], 0).argmax())] if "mosei" in preds else "-"
        po = CLASSES[int(np.mean(preds["ours"], 0).argmax())] if "ours" in preds else "-"
        agree += pm == po
        print(f"  {s:6.1f}-{e:6.1f} {lab:8} | {cells[0]} {cells[1]} | {pm:16} {po:16}")
    print(f"  late-fusion prediction identical on {agree}/{len(labels)} clips")

    print("\n== columns furthest off in clip means (median over clips, training SDs) ==")
    for name, cols in (("face", FACE_COLS), ("voice", AUDIO_COLS)):
        if z[name]:
            med = np.median(np.vstack(z[name]), axis=0)
            top = np.argsort(-med)[:6]
            print(f"  {name}: " + ", ".join(f"{cols[i]} {med[i]:.2f}" for i in top))
    print(f"\nwork files: {work}")


if __name__ == "__main__":
    main()
