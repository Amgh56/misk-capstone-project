# Technical notes

## Pipeline

```
upload ─► ehaa/prepare.py ─► X_face (46) / X_voice (74) ─► ehaa/model_socket.py ─► app.py
           ffmpeg, OpenFace,    clip means, as in the          scikit-learn / PyTorch
           COVAREP (Octave)     training notebook
```

- **Face:** OpenFace `FeatureExtraction` produces 46 columns per frame: gaze (8), `pose_Rx/Ry/Rz`,
  17 `AU*_r` and 18 `AU*_c`. Frames are kept only where `success == 1`, NaN/inf values become 0, and
  the frames are averaged over the clip. A photo goes through `FaceLandmarkImg`, which uses the most
  confident face.
- **Voice:** the audio is converted to 16 kHz mono and run through `COVAREP_feature_extraction.m`
  (10 ms frames, 74 columns in CMU-MOSEI's order). NaN/inf values become 0, then the frames are averaged.
  COVAREP always runs on the whole recording, as CMU-MOSEI did. `creak` is normalised over the whole
  file, so analysing short cut-out pieces gives different values.
- **Models:** `models/face_model.joblib` and `models/voice_model.joblib` are StandardScaler +
  LogisticRegression pipelines. The app averages their probabilities (late fusion).
  `models/config.json` is checked at startup. If its classes, face columns or voice size differ from
  what the loader produces, the models are disabled. If its scikit-learn version differs from the
  installed one, there's a warning. Use scikit-learn **1.6.1**, which is pinned in `environment.yml`.

## Settings

The web app reads these environment variables:

| Variable | What it sets | Default |
|---|---|---|
| `MAX_SECONDS` | How much of each upload is analysed, in seconds | 30 |
| `MAX_UPLOAD_MB` | Largest upload accepted, in MB | 100 |
| `WORKERS` | How many jobs run at the same time | 1 |
| `PORT` | Port the server listens on | 7860 |

## Swapping in other models

Drop files into `models/`; file names don't matter. Each model's input size tells the socket what it
needs: 46 = face, 74 = voice, 120 = early fusion `[face, voice]`.

| Model | Save it as |
|---|---|
| scikit-learn pipeline | `joblib.dump(model, "models/face_model.joblib")` |
| `EmotionLSTM` (notebook) | `torch.save({"state_dict": m.state_dict(), "mean": mean, "std": std}, "models/lstm_face.pt")` |

- **The LSTM needs `mean` and `std`.** It normalises its inputs with training statistics, and the
  weights alone don't include them. PyTorch isn't in `environment.yml`, so install it for LSTM models.
- **Facet models won't load.** Models trained on Facet features (35 inputs) are rejected, because Facet
  is proprietary and can't run here.
- **Order of preference:** early fusion, then late fusion, then face only, then voice only.

## COVAREP under Octave

COVAREP was written for MATLAB. `ehaa/octave_shims/` adds the functions Octave lacks, with MATLAB
behaviour:

- `findpeaks` with MATLAB's defaults
- `ifft(..., 'symmetric')`
- `interp1q`
- `getReport`
- `sim`, which evaluates COVAREP's creak neural network. That network otherwise needs MATLAB's Neural
  Network Toolbox, and without it COVAREP silently writes `creak = 0`.

Set `COVAREP_RUNNER=matlab` to use MATLAB instead.

**Speed:** COVAREP needs about 5-7 s of CPU time per second of audio. OpenFace is much faster.

## Checking against CMU-MOSEI

`scripts/validate_mosei.py` downloads a CMU-MOSEI video that is still on YouTube and runs the demo's
extraction on it. It then reads the same video's features from the dataset on Hugging Face and compares
them: frame by frame, per clip average, and by the model's prediction.

```bash
conda install -n ehaa -c conda-forge h5py huggingface_hub fsspec yt-dlp deno
python scripts/validate_mosei.py --video TBCjKGYBNIo --clips 6
```

## Batch extraction without the web app

```bash
python -m ehaa.prepare clip.mp4 photo.jpg talk.wav --segment 0 --out features.npz
```

This writes the training notebook's array names (`X_face`, `X_voice`, `S_face`, `S_voice`, ...).
`--segment N` cuts long files into N-second clips.
