<p align="center"><img src="static/logo.png" width="220" alt="Eha'a: face + voice = emotion"></p>

# Eha'a

Eha'a guesses the emotion in a short clip from the speaker's face and voice. Upload a video, and
optionally a separate audio file, to get one of seven emotions: anger, disgust, fear, happy, neutral,
sad or surprise.

## How it works

1. **Face:** [OpenFace](https://github.com/TadasBaltrusaitis/OpenFace) measures facial action units,
   gaze and head pose in every frame of the video.
2. **Voice:** [COVAREP](https://covarep.github.io/covarep/) measures 74 voice features from the audio.
3. **Prediction:** the face model and the voice model each give a probability for every emotion, and the
   app averages the two. Both models were trained on the [CMU-MOSEI](http://multicomp.cs.cmu.edu/resources/cmu-mosei-dataset/) dataset.

## Run it

With Docker:

```bash
docker build -t ehaa .
docker run -p 7860:7860 ehaa
```

Without Docker (Linux or WSL, with [miniforge](https://github.com/conda-forge/miniforge); no sudo needed):

```bash
./scripts/setup_tools.sh   # once, about 20 minutes
./run_app.sh
```

Then open http://localhost:7860.

## Deploy

The app needs a host that runs a Docker container, such as Hugging Face Spaces (Docker), Render,
Railway or Google Cloud Run. Serverless hosts like Vercel won't work: OpenFace and COVAREP are large
native programs, and one prediction takes a couple of minutes.

On **Hugging Face Spaces**, create a Space with the Docker SDK, push this repository to it, and put
this at the top of the Space's `README.md`:

```yaml
---
title: Eha'a
sdk: docker
app_port: 7860
---
```

Optional settings (environment variables): `MAX_SECONDS` (how much of each upload is analysed,
default 30), `MAX_UPLOAD_MB` (default 100), `WORKERS` (jobs at the same time, default 1).

## Project layout

```
app.py              web server
static/             web page and logo
ehaa/               feature extraction and model loading
models/             trained models
scripts/            setup, and a check against CMU-MOSEI
notebooks/g11.ipynb data preparation and model training
docs/NOTES.md       technical notes
```

## Credits

[OpenFace](https://github.com/TadasBaltrusaitis/OpenFace) (free for non-commercial research use only),
[COVAREP](https://github.com/covarep/covarep) (LGPL) and the
[CMU-MOSEI](http://multicomp.cs.cmu.edu/resources/cmu-mosei-dataset/) dataset.
