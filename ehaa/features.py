"""Feature definitions and clip aggregation, copied from g11.ipynb.

Everything here must stay identical to the notebook, otherwise the model sees
inputs that look different from what it was trained on.
"""
import numpy as np

T = 50  # snapshots per clip (notebook cell 33)

# np.unique(y) in the notebook -> alphabetical order. This is the output order
# of every model (sklearn's classes_ and the LSTM head).
CLASSES = ["anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# OpenFace 2 columns kept in notebook cell 52, in the same order:
# names starting with "AU" or "gaze_", plus pose_Rx/Ry/Rz.
_AUS_R = ["01", "02", "04", "05", "06", "07", "09", "10", "12", "14", "15",
          "17", "20", "23", "25", "26", "45"]
_AUS_C = ["01", "02", "04", "05", "06", "07", "09", "10", "12", "14", "15",
          "17", "20", "23", "25", "26", "28", "45"]
FACE_COLS = (
    ["gaze_0_x", "gaze_0_y", "gaze_0_z", "gaze_1_x", "gaze_1_y", "gaze_1_z",
     "gaze_angle_x", "gaze_angle_y", "pose_Rx", "pose_Ry", "pose_Rz"]
    + [f"AU{a}_r" for a in _AUS_R]
    + [f"AU{a}_c" for a in _AUS_C]
)
assert len(FACE_COLS) == 46

# COVAREP_feature_extraction.m output columns (74).
AUDIO_COLS = (
    ["F0", "VUV", "NAQ", "QOQ", "H1H2", "PSP", "MDQ", "peakSlope", "Rd",
     "Rd_conf", "creak"]
    + [f"MCEP_{i}" for i in range(25)]
    + [f"HMPDM_{i}" for i in range(25)]
    + [f"HMPDD_{i}" for i in range(13)]
)
assert len(AUDIO_COLS) == 74

FACE_DIM, AUDIO_DIM = len(FACE_COLS), len(AUDIO_COLS)
COVAREP_STEP = 0.01  # seconds between COVAREP frames


def clean(feats):
    """Notebook: feats[~np.isfinite(feats)] = 0"""
    feats = np.asarray(feats, dtype=np.float64).copy()
    feats[~np.isfinite(feats)] = 0
    return feats


def to_sequence(feats, times, s, e):
    """Squash the frames of one clip into T=50 time slices (notebook cell 33).

    feats: (n_frames, dim) already filtered to the clip; times: frame start times.
    """
    dim = feats.shape[1]
    bins = ((times - s) / (e - s) * T).astype(int).clip(0, T - 1)
    sums = np.zeros((T, dim))
    counts = np.zeros(T)
    np.add.at(sums, bins, feats)
    np.add.at(counts, bins, 1)
    filled = np.where(counts > 0)[0]
    sums[filled] /= counts[filled, None]
    # empty slices copy the nearest earlier slice
    pos = (np.searchsorted(filled, np.arange(T), side="right") - 1).clip(0)
    return sums[filled[pos]].astype(np.float32)


def face_clip(feats, times, success, s, e):
    """OpenFace -> (mean (46,), sequence (50, 46)) or (None, None) if no face.

    Notebook cell 52: keep frames inside [s, e) where OpenFace succeeded.
    """
    keep = (times >= s) & (times < e) & (success == 1)
    if not keep.any():
        return None, None
    f = feats[keep]
    return f.mean(axis=0).astype(np.float32), to_sequence(f, times[keep], s, e)


def audio_clip(feats, starts, ends, s, e):
    """COVAREP -> (mean (74,), sequence (50, 74)) or (None, None) if no frames.

    Notebook cell 24 (mean) keeps frames fully inside [s, e];
    cell 33 (sequence) keeps frames whose start is in [s, e).
    """
    keep_mean = (starts >= s) & (ends <= e)
    keep_seq = (starts >= s) & (starts < e)
    if not keep_mean.any() or not keep_seq.any():
        return None, None
    return (feats[keep_mean].mean(axis=0).astype(np.float32),
            to_sequence(feats[keep_seq], starts[keep_seq], s, e))
