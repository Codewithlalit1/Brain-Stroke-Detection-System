# Stroke Classifier

A machine learning pipeline that classifies stroke survivors vs. healthy controls from physiological signals, with a web UI for per-patient prediction and feature-importance visualization.

## Dataset

**PhysioNet – Cerebral Vasoregulation in Elderly with Stroke (CVES)**
- 60 stroke survivors, 60 healthy controls
- Signals: ECG, arterial blood pressure (ABP), heart rate, SpO₂, respiration
- Format: WFDB (`.dat` + `.hea` pairs)
- Download: https://physionet.org/content/cves/1.0.0/

## Features Extracted

| Category | Features |
|---|---|
| HRV (time domain) | SDNN, RMSSD, pNN50, mean RR |
| HRV (frequency domain) | LF power, HF power, LF/HF ratio |
| BP variability | Systolic mean/std, diastolic mean/std, pulse pressure |
| Baroreflex | BRS via sequence method, LF gain |

## Project Structure

```
stroke-classifier/
├── data/
│   ├── raw/                  # WFDB files (not committed)
│   └── processed/            # Extracted features CSV
├── src/
│   ├── data_loader.py        # Reads and validates WFDB records
│   ├── feature_extractor.py  # Computes HRV, BP, baroreflex features
│   ├── train_model.py        # Trains XGBoost classifier, saves model
│   └── predict.py            # Runs inference on a single record
├── models/                   # Saved model artifacts (not committed)
├── web/
│   ├── app.py                # Flask API server
│   ├── static/               # CSS and JS (Plotly charts)
│   └── templates/            # HTML pages
└── notebooks/                # Exploratory analysis
```

## Setup

### 1. Clone and create environment

```bash
git clone <repo-url>
cd stroke-classifier
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

```bash
# Option A – wfdb CLI (downloads all records)
python -c "import wfdb; wfdb.dl_database('cves', dl_dir='data/raw')"

# Option B – manual download from PhysioNet
# Visit https://physionet.org/content/cves/1.0.0/
# Place all .dat and .hea files under data/raw/
```

### 4. Extract features

```bash
python src/feature_extractor.py
# Writes data/processed/features.csv
```

### 5. Train the classifier

```bash
python src/train_model.py
# Saves models/xgb_classifier.joblib and models/scaler.joblib
# Prints cross-validation accuracy and SHAP summary plot
```

### 6. Run the web app

```bash
python web/app.py
# Visit http://localhost:5000
```

## Usage

Once the app is running, open `http://localhost:5000` in your browser.

- **Upload** a patient's `.hea` file (the `.dat` file must be in the same directory)
- The app extracts features, runs the classifier, and returns:
  - Stroke / Control prediction with confidence score
  - Bar chart of SHAP values showing which features drove the prediction
  - Comparison of the patient's features against the training population

## Model Performance

Performance is evaluated with stratified 5-fold cross-validation (120 samples total).
Results are printed during `train_model.py` and include accuracy, AUC-ROC, and a confusion matrix.

## License

This project is for research and educational purposes.
Dataset © PhysioNet / MIT Laboratory for Computational Physiology.
