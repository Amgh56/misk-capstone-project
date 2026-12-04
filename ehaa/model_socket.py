"""Model socket: drop trained model files into ./models and they are picked up.

Supported files (the libraries the notebook trains with):

  *.joblib / *.pkl   scikit-learn model with predict_proba, e.g. the notebook's
                     make_pipeline(StandardScaler(), LogisticRegression(...)).
                     Save with:  joblib.dump(face_model, "models/lr_face.joblib")

  *.pt / *.pth       PyTorch EmotionLSTM (class below, same as the notebook). Either
                       a) a plain state_dict  + a sidecar "<same name>.norm.npz"
                          holding the training mean/std, or
                       b) one dict: {"state_dict": ..., "mean": ..., "std": ...}
                     The LSTM normalises its input inside train_lstm(), so mean/std
                     are REQUIRED; without them its predictions are meaningless.
                     Save with (inside train_lstm, or recompute mean/std the same way):
                       torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std},
                                  "models/lstm_face.pt")

Which modality a model uses is read from its input size, so file names don't matter:
  46 -> OpenFace face   74 -> COVAREP voice   120 -> early fusion [face, voice]
(35 / 109 means it was trained on Facet, which can't be computed at deploy time.)
"""
import warnings
from pathlib import Path

import joblib
import numpy as np

from .features import AUDIO_DIM, CLASSES, FACE_DIM

try:  # PyTorch is only needed for LSTM (.pt) models
    import torch
    import torch.nn as nn
except ImportError:
    torch = None

if torch is not None:
    class EmotionLSTM(nn.Module):
        """Identical to g11.ipynb cell 34 so state_dicts load 1:1."""

        def __init__(self, in_dim, hidden=32, n_classes=7, p=0.5):
            super().__init__()
            self.lstm = nn.LSTM(in_dim, hidden, batch_first=True)
            self.drop = nn.Dropout(p)
            self.head = nn.Linear(hidden, n_classes)

        def forward(self, x):
            _, (h, _) = self.lstm(x)
            return self.head(self.drop(h[-1]))


MODALITY_BY_DIM = {FACE_DIM: "face", AUDIO_DIM: "voice", FACE_DIM + AUDIO_DIM: "early"}
FACET_DIMS = {35: "face (Facet)", 35 + AUDIO_DIM: "early (Facet + voice)"}


def _modality(dim, name):
    if dim in MODALITY_BY_DIM:
        return MODALITY_BY_DIM[dim]
    if dim in FACET_DIMS:
        raise ValueError(f"{name}: input size {dim} = {FACET_DIMS[dim]}. Facet features are "
                         f"proprietary and can't be extracted here; use the OpenFace (46-col) model.")
    raise ValueError(f"{name}: unexpected input size {dim} (expected 46, 74 or 120)")


class LoadedModel:
    def __init__(self, name, family, modality, classes, predict_fn):
        self.name, self.family, self.modality = name, family, modality
        self.classes = [str(c) for c in classes]
        self._predict = predict_fn

    def needs(self):
        return {"face": ("face",), "voice": ("voice",), "early": ("face", "voice")}[self.modality]

    def predict_proba(self, arrays, rows):
        """arrays: output of prepare.to_arrays(); rows: index array. Returns (len(rows), n_classes)."""
        probs = self._predict(arrays, rows)
        # reorder columns to the global CLASSES order
        return probs[:, [self.classes.index(c) for c in CLASSES]]

    def __repr__(self):
        return f"<{self.family} {self.modality} model '{self.name}'>"


def _inputs(arrays, rows, modality, seq):
    X = {"face": arrays["S_face" if seq else "X_face"], "voice": arrays["S_voice" if seq else "X_voice"]}
    if modality == "early":  # np.hstack([X_face, X_voice]) / concat on the feature axis
        return np.concatenate([X["face"][rows], X["voice"][rows]], axis=-1)
    return X[modality][rows]


def load_sklearn(path):
    path = Path(path)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        model = joblib.load(path)
    for msg in w:
        if "version" in str(msg.message).lower():
            print(f"WARNING {path.name}: {msg.message}")
    if not hasattr(model, "predict_proba"):
        raise ValueError(f"{path.name}: object has no predict_proba ({type(model).__name__})")
    dim = int(model.n_features_in_)
    modality = _modality(dim, path.name)
    fn = lambda arrays, rows: model.predict_proba(_inputs(arrays, rows, modality, seq=False))
    return LoadedModel(path.name, "logistic", modality, model.classes_, fn)


def load_torch(path):
    path = Path(path)
    if torch is None:
        raise ImportError(f"{path.name}: PyTorch is not installed (needed for LSTM models)")
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # a whole pickled nn.Module (torch.save(model))
        import __main__
        __main__.EmotionLSTM = EmotionLSTM  # notebook-defined class lives in __main__
        obj = torch.load(path, map_location="cpu", weights_only=False)

    meta = {}
    if isinstance(obj, nn.Module):
        state = obj.state_dict()
    elif isinstance(obj, dict) and "state_dict" in obj:
        state, meta = obj["state_dict"], obj
    else:
        state = obj

    norm_file = path.with_name(path.stem + ".norm.npz")
    if norm_file.exists():
        meta = {**dict(np.load(norm_file, allow_pickle=False)), **meta}
    if "mean" not in meta or "std" not in meta:
        raise ValueError(f"{path.name}: missing LSTM normalisation (mean/std). Put them in the "
                         f"checkpoint dict or in {norm_file.name}; see ehaa/model_socket.py.")

    four_h, in_dim = state["lstm.weight_ih_l0"].shape
    n_classes = state["head.weight"].shape[0]
    net = EmotionLSTM(in_dim, hidden=four_h // 4, n_classes=n_classes)
    net.load_state_dict(state)
    net.eval()

    mean = np.asarray(meta["mean"], np.float32).reshape(-1)
    std = np.asarray(meta["std"], np.float32).reshape(-1)
    if mean.shape[0] != in_dim:
        raise ValueError(f"{path.name}: mean has {mean.shape[0]} values, model expects {in_dim}")
    classes = [str(c) for c in meta["classes"]] if "classes" in meta else CLASSES[:n_classes]
    modality = _modality(in_dim, path.name)

    def fn(arrays, rows):
        x = (_inputs(arrays, rows, modality, seq=True) - mean) / std
        with torch.no_grad():
            return torch.softmax(net(torch.tensor(x, dtype=torch.float32)), dim=1).numpy()

    return LoadedModel(path.name, "lstm", modality, classes, fn)


def load_model(path):
    ext = Path(path).suffix.lower()
    if ext in (".joblib", ".pkl", ".pickle"):
        return load_sklearn(path)
    if ext in (".pt", ".pth"):
        return load_torch(path)
    raise ValueError(f"{Path(path).name}: unknown model file type")


class ModelSocket:
    """Loads every model in a folder and runs whatever fits each row."""

    def __init__(self, folder="models"):
        self.models, self.errors = [], {}
        for p in sorted(Path(folder).glob("*")):
            if p.suffix.lower() not in (".joblib", ".pkl", ".pickle", ".pt", ".pth"):
                continue
            try:
                self.models.append(load_model(p))
            except Exception as e:
                self.errors[p.name] = str(e)
        self.check_config(Path(folder) / "config.json")

    def check_config(self, cfg_path):
        """If the modelling team shipped a config.json, make sure our feature recipe matches it.

        A mismatch would not raise anywhere else - the model would just get numbers in the
        wrong order and quietly predict garbage - so any mismatch disables all models.
        """
        if not cfg_path.exists():
            return
        import json
        import sklearn
        from .features import FACE_COLS
        cfg = json.loads(cfg_path.read_text())
        problems = []
        if cfg.get("classes") and list(cfg["classes"]) != CLASSES:
            problems.append(f"classes {cfg['classes']} != loader's {CLASSES}")
        cols = cfg.get("face", {}).get("columns")
        if cols and list(cols) != FACE_COLS:
            problems.append("face columns/order differ from ehaa/features.py FACE_COLS")
        nv = cfg.get("voice", {}).get("n_features")
        if nv and nv != AUDIO_DIM:
            problems.append(f"voice expects {nv} features, loader makes {AUDIO_DIM}")
        if problems:
            self.errors["config.json"] = "; ".join(problems) + " - models disabled"
            self.models = []
        want = cfg.get("versions", {}).get("scikit-learn")
        if want and want != sklearn.__version__:
            self.errors["config.json (version)"] = (f"trained with scikit-learn {want}, running "
                                                    f"{sklearn.__version__} - install {want}")

    def describe(self):
        lines = [f"- `{m.name}`: {m.family}, {m.modality}" for m in self.models]
        lines += [f"- `{n}`: **failed** - {e}" for n, e in self.errors.items()]
        return "\n".join(lines) or "- no models in `models/` yet"

    def predict(self, arrays):
        """Returns (results, final) where results = {label: probs (n, 7) with NaN where not applicable}
        and final = (label used per row, probs (n, 7))."""
        n = len(arrays["has_face"])
        have = {"face": arrays["has_face"], "voice": arrays["has_voice"]}
        results = {}
        for m in self.models:
            ok = np.all([have[k] for k in m.needs()], axis=0)
            p = np.full((n, len(CLASSES)), np.nan)
            if ok.any():
                p[ok] = m.predict_proba(arrays, np.where(ok)[0])
            results[f"{m.family} {m.modality}"] = p
        # Late fusion = average of the face and voice experts (notebook cell 39).
        for fam in ("logistic", "lstm"):
            f, v = results.get(f"{fam} face"), results.get(f"{fam} voice")
            if f is not None and v is not None:
                results[f"{fam} late"] = (f + v) / 2

        # Final answer per row: first model in this order that produced something.
        order = [f"{fam} {mod}" for mod in ("early", "late", "face", "voice") for fam in ("logistic", "lstm")]
        used = np.array([""] * n, dtype=object)
        final = np.full((n, len(CLASSES)), np.nan)
        for label in order:
            if label not in results:
                continue
            take = (used == "") & ~np.isnan(results[label]).any(axis=1)
            used[take], final[take] = label, results[label][take]
        return results, (used, final)
