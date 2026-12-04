<p align="center"><img src="static/logo.png" width="220" alt="Eha'a: face + voice = emotion"></p>

# Eha'a

Eha'a guesses the emotion in a short clip from the speaker's face and voice. Upload a video, and
optionally a separate audio file, to get one of seven emotions: anger, disgust, fear, happy, neutral,
sad or surprise.

## Demo

<p align="center"><img src="docs/screenshots/demo.gif" width="560" alt="Choosing a video, waiting while features are extracted, and getting the emotion with its probabilities"></p>
<p align="center"><sub>A real run on a 12-second clip. The ~95 seconds of feature extraction are sped up 16×.</sub></p>

<table>
  <tr>
    <th>1. Choose a video</th>
    <th>2. Face features (OpenFace)</th>
    <th>3. Voice features (COVAREP)</th>
    <th>4. Result</th>
  </tr>
  <tr valign="top">
    <td><img src="docs/screenshots/3-file-chosen.png" alt="Upload form with a video chosen"></td>
    <td><img src="docs/screenshots/4-processing-face.png" alt="Progress card: extracting face features"></td>
    <td><img src="docs/screenshots/5-processing-voice.png" alt="Progress card: extracting voice features, with a timer"></td>
    <td><img src="docs/screenshots/6-result.png" alt="Result: Happy, with a bar for each emotion and a face / voice / combined breakdown"></td>
  </tr>
</table>

While it works, the page shows the current step and a running timer:

<p align="center"><img src="docs/screenshots/processing.gif" width="548" alt="Spinner with the step name and an elapsed-time counter"></p>

<details>
<summary>More screenshots</summary>

| Start page | Nothing chosen | On a phone |
|---|---|---|
| <img src="docs/screenshots/1-start.png" width="320" alt="Start page with the upload form"> | <img src="docs/screenshots/2-error-no-file.png" width="320" alt="Error message: choose a video, an audio file, or both"> | <img src="docs/screenshots/7-result-phone.png" width="180" alt="Result page at phone width"> |

</details>

## How it works

<p align="center"><img src="docs/architecture.svg" alt="Video goes through OpenFace and a face model, audio through COVAREP and a voice model; their probabilities are averaged into one of seven emotions"></p>

1. **Face:** [OpenFace](https://github.com/TadasBaltrusaitis/OpenFace) measures facial action units,
   gaze and head pose in every frame of the video.
2. **Voice:** [COVAREP](https://covarep.github.io/covarep/) measures 74 voice features from the audio.
3. **Prediction:** the face model and the voice model each give a probability for every emotion, and the
   app averages the two. Both models were trained on the [CMU-MOSEI](http://multicomp.cs.cmu.edu/resources/cmu-mosei-dataset/) dataset.

## Analysis and training

The data preparation, analysis and model training were done in
[notebooks/Final Notebook.ipynb](notebooks/Final%20Notebook.ipynb). It compares face-only, voice-only,
early-fusion and late-fusion models. Early and late fusion performed about the same, so the app uses
late fusion.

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

## Project layout

```
app.py              web server
static/             web page and logo
ehaa/               feature extraction and model loading
models/             trained models
scripts/            setup, and a check against CMU-MOSEI
notebooks/          data preparation, analysis and model training
docs/NOTES.md       technical notes
```

## About

Eha'a studies whether reading the face and the voice together recognises emotion better than either
one alone. It was built as our capstone project for the Misk × Samsung Innovation Campus AI Course
(2026).

## Credits

[OpenFace](https://github.com/TadasBaltrusaitis/OpenFace) (free for non-commercial research use only),
[COVAREP](https://github.com/covarep/covarep) (LGPL) and the
[CMU-MOSEI](http://multicomp.cs.cmu.edu/resources/cmu-mosei-dataset/) dataset.
