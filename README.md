# DigitAI — Handwritten Digit Recognition

ANN CIE-II project for Zeal College of Engineering and Research, Pune.

## Run on Ubuntu

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
python generate_materials.py
streamlit run app.py
```

Upload a PNG/JPG containing one digit. The app preprocesses it, predicts the class, and shows all class probabilities.

The app also shows the preprocessed image, explains the actual ANN architecture, validates blank/invalid input, and displays the measured confusion matrix and accuracy.

## Project structure

`model.py` defines the 128–64–10 MLP; `preprocessing.py` normalises and centres images; `train.py` trains and evaluates; `predict.py` performs CLI prediction; `app.py` is the dashboard. Generated metrics and plots are in `outputs/`, the model is in `models/`, and submission documents are in `documentation/` and `presentation/`.

TensorFlow/Keras MNIST is used automatically when available. The current Python 3.14 environment uses the reproducible scikit-learn public digits fallback because TensorFlow has no installed compatible build; this is recorded in the report and results JSON.

## Retrain

```bash
source .venv/bin/activate
python train.py
python generate_materials.py
```

## Troubleshooting

Run commands from the project root and ensure `.venv` is activated. If an uploaded image is predicted poorly, use a single high-contrast, centred digit with minimal background. Student details remain editable placeholders in the PPT/report.

See `screenshots/README.md` for the genuine evidence required for the final report and presentation.
