# Handwritten Digit Lab

EE5130 Artificial Intelligence and Machine Learning mini exhibition. Draw on a VEIKK VK430, mouse, or touchscreen and inspect the actual MNIST-style image sent to the model adapters. Everything runs on your Windows laptop via loopback.

## Windows setup

Install Python 3.12 and Node.js 22.12+ or 24 LTS. If you are integrating models, agree on a Python version supported by the exported models' dependencies. Run these PowerShell commands from the project root while online.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements-dev.txt
npm.cmd ci --prefix frontend
```

Start the backend in one terminal and the frontend in another.

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

```powershell
npm.cmd run dev --prefix frontend
```

Open http://127.0.0.1:5173. Predict crops, scales, and centers the drawing even when the status reads **Preprocessing only**. Enter predicts, Escape clears, and Ctrl+Z undoes the last stroke or removes the uploaded PNG. Undo after an upload restores the previous drawing. Use the buttons when a control has keyboard focus.

## Test the VEIKK VK430

Plug the tablet in and verify that Windows moves the cursor when you hover the pen. In the browser, draw a digit, move outside the pad mid-stroke, and release. The pad captures the pointer until you lift it, and the ink is clipped at the boundary. Try Undo, change the width, and draw again. Resize the browser and verify pen contact still aligns with the stroke. Test with a mouse or touch if available. The app uses standard Pointer Events and the width slider sets the stroke thickness.

## Exhibition and offline use

Build once while dependencies are present. Stop the Vite server, then start or restart FastAPI and open http://127.0.0.1:8000. FastAPI serves the built dashboard and API on the same port. The app uses local files, system fonts, and no external services at runtime.

```powershell
npm.cmd run build --prefix frontend
.\.venv\Scripts\python.exe -m pytest backend/tests
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Rehearse with Wi-Fi disconnected and every supplied model installed. Also run through the preprocessing flow without artifacts as a fallback. To test prediction cards with a fixed, score-free response, stop the backend and restart it in explicit mock mode.

```powershell
$env:DIGIT_MOCK_MODE = '1'
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Stop the process and run `Remove-Item Env:DIGIT_MOCK_MODE` before restarting for inference. Mock mode ignores the model registry but still validates and preprocesses every image.

### Optional CNN Ensemble runtime

The verified Windows CPU runtime uses Python 3.11, TensorFlow 2.21.0, Keras 3.13.2, NumPy 2.4.6, and scikit-learn 1.6.1. Use a separate environment for the CNN-enabled backend.

```powershell
py -3.11 -m venv .venv-cnn
.\.venv-cnn\Scripts\python.exe -m pip install -r backend/requirements-cnn.txt
.\.venv-cnn\Scripts\python.exe -m pip check
npm.cmd run build --prefix frontend
.\.venv-cnn\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Keep all three `cnn_seed*.keras` files under `models/cnn_ensemble/`. The first CNN prediction or Compare All request imports TensorFlow and loads the three members once per backend process. Later requests reuse them. The members read the app's normalized white-on-black 28×28 pixels directly and average three softmax vectors. The Colab reference starts with MNIST-ready images. The live canvas normalizer uses a centered bounding-box crop.

The standard backend environment still serves the other classifiers and k-Means without TensorFlow. If the required CNN packages or files are missing, the CNN entry is skipped at startup. If a configured runtime fails during lazy initialization, the prediction response reports that model's error and the backend log records the cause. Restart after correcting the environment.

## Colab handoff

The active registry includes the supplied k-NN and raw-pixel SVM exports. Install their matching NumPy and scikit-learn versions in the project environment before starting FastAPI.

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend/requirements-knn.txt
.\.venv\Scripts\python.exe -m pip check
```

The dashboard lists loaded classifiers from `/health`. Select one classifier or **Compare All** to run all loaded classifiers on the same input.

**SVM (RBF, raw pixels)** consumes the same normalized 784-pixel input as k-NN. It was trained on raw pixels with an RBF kernel, and the dashboard displays only its digit because probability estimation was disabled at training time. The supplied `svm_reference.npz` contains model-ready `images` and the expected Colab `predictions`. Feed these arrays directly to the model adapter when checking export parity.

1. **k-NN.** Export the fitted scikit-learn pipeline with `joblib.dump(fitted_pipeline, "knn.joblib")`. It must accept a batch shaped `(n, 784)` of row-major float32 pixels, white ink on black, normalized to [0, 1]. Put the file in `models/` and copy the matching entry from `models/registry.example.json` into a JSON array in `models/registry.json`. Install the export's matching Python dependency versions locally before restarting FastAPI. Only load trusted joblib files, since deserializing them can execute Python code.
2. **QDA.** Repeat with its own fitted pipeline and registry entry. For HOG, PCA, deskewing, feature scaling or any other training-specific step, require the exact original transform, including fitted state and parameters, in the saved pipeline. A classifier trained on extracted features cannot be given raw pixels directly. Put any pickled custom transformers in an importable module and supply its source and dependencies, since Colab notebook-only definitions may fail to deserialize.
3. **CNN.** Export with `model.save("cnn.keras")`. Install the compatible TensorFlow version and add the CNN entry. Specify `nhwc` for `(n, 28, 28, 1)` or `flat` for `(n, 784)`. Supply class labels in exact output-column order and declare `softmax` or `logits`. Include the exact inference transforms in the saved graph or implement them in a dedicated adapter with the corresponding assets.

For each export, include the dependency lock or exact versions, a written input contract, and reference inputs with expected outputs. Compare reference outputs locally before exhibiting. If the training contract differs from this app's normalized pixels, adapt it explicitly in `backend/models.py`. If a model needs the original image for an earlier transform, the input contract and adapter interface must be extended to pass that data. Each configured artifact loads once per server process. Missing or incompatible entries are logged and skipped. The registry example is a template and contains no artifacts.

## HTTP API

For **Cluster Interpretation (Labeled Evaluation)**, place the independent Colab export at `models/kmeans_labeled_evaluation.npz` and restart FastAPI. Export a nonnegative integer array named `counts` with shape `(10, 10)`. Rows must use the saved centroid order and columns must use true validation digit labels 0–9. Build the table from assignments made by the existing fitted k-Means model on labeled validation images. The labels are only used to tally counts after assignment. The interpretation is optional and leaves cluster assignment available if the file is missing or invalid.

All POST requests take JSON shaped like `{"image":"data:image/png;base64,<base64 bytes>"}`. Single-frame PNGs may be up to 4 MiB and 2048 pixels per side. Blank or invalid input returns HTTP 422 and excess request-body size returns 413. Failures contain `detail` as a message or a validation error list.

`POST /predict` also accepts an optional `"model": "k-NN"` field to select a single loaded classifier by its exact name. Omit the field or send `null` to use Compare All. An unavailable model returns HTTP 404.

| Route | Response fields |
| --- | --- |
| GET /health | `status` is `ok`, `mode` is `preprocess_only`, `mock`, or `real`, and `models` lists loaded model names |
| POST /preprocess | `preview` is a grayscale PNG data URL and `width` and `height` are both 28 |
| POST /predict | `mode`, `preview`, `predictions` and `errors` |

Prediction entries contain `model`, `digit` and an optional `score` object with `value` in [0, 1] and a descriptive `label`. Errors contain `model` and `message`. scikit-learn scores come from the predicted class's `predict_proba` estimate and CNN scores come from the declared softmax output. These scores may be uncalibrated. Logits and mock responses omit scores.

## Live handwriting limitations

Use one clearly separated, high-contrast digit. The preprocessing heuristic estimates background tone from the border, detects ink, retains grayscale edges, and fits the crop in a 20-pixel box centered in a 28-pixel image. Transparent PNGs work best with dark ink. Noisy photographs, shadows, tight crops, and drawings that fill the border may give poor crops. Pen pressure, writing style, and device sampling may differ from the MNIST training distribution. The demo does not assign digit labels to unsupervised clusters or report accuracy from individual predictions.
