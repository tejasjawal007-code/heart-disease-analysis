# Heart Disease Prediction System

A multi-model deep learning ensemble for binary cardiac risk classification, served through an interactive Streamlit web application.

---

## Overview

Cardiovascular disease remains a leading cause of mortality worldwide, and early detection significantly improves patient outcomes. This project builds a stacking ensemble of five heterogeneous deep learning architectures — each approaching the classification task from a distinct inductive bias — combined via a learned meta-model that aggregates both the base model predictions and their intermediate feature representations.

The objective is to predict the presence or absence of heart disease from 11 structured clinical features, achieving reliable discrimination without overfitting to any single modeling assumption. The system is deployed as a multi-page Streamlit application that accepts patient data, runs inference across all models in real time, and returns a calibrated risk probability alongside per-model breakdowns and feature impact scores.

---

## Features

| Feature | Description |
|---|---|
| Multi-architecture Ensemble | Five distinct deep learning models (ResMLP, CNN1D, GRU, Transformer, TabNet) trained independently on the same dataset |
| Stacking Meta-Learner | A secondary MLP trained on concatenated base model probabilities and bottleneck feature vectors (325-dimensional input) |
| Real-Time Inference | Full ensemble inference completes in under one second on CPU |
| Model Contribution Analysis | Per-model probability and relative influence displayed as interactive Plotly charts |
| Feature Impact Display | Input feature values ranked by normalized absolute contribution to the prediction |
| Calibrated Decision Threshold | Classification threshold tuned on validation data to balance sensitivity and specificity |
| Local Processing | All inference runs client-side; no patient data is transmitted externally |

---

## Tech Stack

| Category | Tools / Libraries |
|---|---|
| Language | Python 3.x |
| Deep Learning | PyTorch |
| Data Processing | NumPy, Pandas, scikit-learn |
| Feature Engineering | scikit-learn PolynomialFeatures (degree=2, interaction terms) |
| Preprocessing | scikit-learn StandardScaler, LabelEncoder |
| Web Application | Streamlit |
| Visualization | Plotly Express, Plotly Graph Objects |
| Serialization | Python pickle (model weights via PyTorch state dicts, preprocessors via pickle) |

---

## Architecture

```
Raw Clinical Input (11 features)
        |
        v
Label Encoding + Standard Scaling + Polynomial Interaction Features
        |
        v
Base Models (trained in parallel, independently)
  ┌────────────┬───────────┬─────────────┬───────────────┬──────────┐
  ResMLP      CNN1D       GRU           Transformer     TabNet
  (skip conn) (1D conv)   (bidirectional)(self-attention)(step attn)
  ┌────────────┴───────────┴─────────────┴───────────────┴──────────┐
  |  Each outputs: probability (1) + bottleneck features (64)       |
  └─────────────────────────────────────────────────────────────────┘
        |
        v
Meta-Feature Vector = [5 × prob] + [5 × 64 features] = 325 dimensions
        |
        v
Meta-Learner MLP (256 → 128 → 64 → 1, sigmoid)
        |
        v
Final Risk Probability + Binary Classification
```

---

## Workflow

1. **Data Preparation** — Load the cleaned dataset, apply label encoding to categorical variables, compute degree-2 polynomial interaction terms, and fit a StandardScaler. Preprocessor objects are serialized to disk for inference-time reuse.

2. **Base Model Training** — Each of the five architectures is trained independently on the full feature matrix. Training uses cross-entropy loss with dropout regularization. After training, each model's intermediate `feat_layer` output (64-dimensional) is extracted for all validation and test samples.

3. **Meta-Feature Construction** — For each sample, concatenate the five base model predicted probabilities with the five sets of 64-dimensional feature vectors, producing a 325-dimensional meta-feature vector.

4. **Meta-Model Training** — The `UltimateMetaDeepEnsembler` (a four-layer MLP with batch normalization and dropout) is trained on the meta-feature vectors derived from the validation split, learning an optimal combination of base model outputs.

5. **Threshold Calibration** — The decision threshold is tuned on validation-set predictions to maximize the balance between precision and recall, rather than defaulting to 0.5.

6. **Application Deployment** — The trained models, scaler, polynomial transformer, and label encoders are loaded into a Streamlit app. User-supplied clinical inputs are preprocessed identically to training data, passed through all models, and the final risk probability is displayed with interactive visualizations.

---

## Dataset

| Property | Value |
|---|---|
| Source | Aggregated heart disease dataset (UCI Heart Disease variants) |
| File | `HeartDisease_without_outlier.xlsx` |
| Rows | 2,328 (after outlier removal) |
| Columns | 12 (11 features + 1 binary target) |
| Target | `target` — 0 = No Heart Disease, 1 = Heart Disease |
| Outlier Treatment | Removed prior to modeling (file name reflects this) |

**Feature Descriptions**

| Feature | Type | Description |
|---|---|---|
| `age` | Integer | Patient age in years |
| `sex` | Binary | 1 = Male, 0 = Female |
| `chest pain type` | Categorical (0-3) | 0 = Typical Angina, 1 = Atypical Angina, 2 = Non-anginal, 3 = Asymptomatic |
| `resting bp s` | Integer | Resting blood pressure (mm Hg) |
| `cholesterol` | Integer | Serum cholesterol (mg/dL) |
| `fasting blood sugar` | Binary | 1 if fasting blood sugar > 120 mg/dL |
| `resting ecg` | Categorical (0-2) | 0 = Normal, 1 = ST-T Abnormality, 2 = LV Hypertrophy |
| `max heart rate` | Integer | Maximum heart rate achieved |
| `exercise angina` | Binary | 1 = Exercise-induced angina present |
| `oldpeak` | Float | ST depression induced by exercise relative to rest |
| `ST slope` | Categorical (0-2) | Slope of peak exercise ST segment |

---

## Data Preprocessing

- **Categorical Encoding** — LabelEncoder applied to categorical features; encoders serialized to `label_encoders.pkl`.
- **Polynomial Feature Expansion** — `PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)` generates pairwise interaction terms, increasing feature dimensionality before scaling.
- **Standardization** — `StandardScaler` applied after polynomial expansion; fit on training data only, applied to validation and test sets. Serialized to `scaler.pkl`.
- **Train/Validation/Test Split** — Data is split prior to any fitting; the meta-model is trained exclusively on validation-set meta-features to avoid leakage from base model training.

---

## Models and Methodology

| Model | Architecture | Rationale |
|---|---|---|
| ResMLP | Feedforward MLP with residual skip connections, BatchNorm, Dropout | Strong baseline for tabular data; skip connections allow deeper networks without vanishing gradients |
| CNN1D | 1D convolutional layers (16 → 32 filters) followed by max pooling | Captures local feature group patterns; spatially invariant to feature ordering within groups |
| GRU | Bidirectional GRU treating the feature vector as a sequence | Models dependencies between features as sequential transitions; bidirectionality captures forward and backward context |
| Transformer | Multi-head self-attention (8 heads, 3 layers, d_model=64) | Explicitly models global pairwise relationships between all features regardless of position |
| TabNet | Step-wise sequential attention mechanism (4 steps) selecting feature subsets at each step | Designed specifically for tabular data; provides interpretable feature selection per inference step |
| Meta-Learner (MLP) | 4-layer MLP (325 → 256 → 128 → 64 → 1) with BatchNorm and Dropout | Learns optimal combination of base model outputs and intermediate representations via stacking |

All base models expose an `extract_features` method that returns the output of their bottleneck layer (64-dimensional), enabling the stacking procedure.

---

## Evaluation

The following metrics were used to evaluate model performance, chosen for their suitability to binary classification with potential class imbalance:

| Metric | Rationale |
|---|---|
| Accuracy | Overall correctness; baseline comparison metric |
| Precision | Fraction of predicted positives that are true positives |
| Recall (Sensitivity) | Fraction of actual positives correctly identified; critical in clinical screening |
| F1-Score | Harmonic mean of Precision and Recall; balances both concerns |
| ROC-AUC | Threshold-independent discrimination ability across all operating points |

Performance results are stored in `final_results.csv` and displayed in the application's introduction page. The reported ensemble accuracy is **95.44%** on the test set.

---

## Results

- The stacking ensemble achieves 95.44% accuracy on the held-out test set, outperforming individual base models.
- The meta-learner benefits from both the diversity of base model architectures and the richer 325-dimensional meta-feature space (probabilities + bottleneck features), rather than relying on probability aggregation alone.
- Threshold calibration on the validation set shifts the operating point from 0.5 to a value that maximizes the F1 trade-off, which is reflected in the gauge visualization during inference.

---

## Visualizations

The Streamlit application provides the following interactive outputs after inference:

- **Risk Gauge** — Plotly indicator showing final risk probability (0–100%), color-coded by risk zone (green / yellow / red), with the calibrated threshold marked.
- **Model Confidence Bar Chart** — Per-model predicted probability displayed as a bar chart with a 50% decision line.
- **Model Contribution Pie Chart** — Normalized relative influence of each base model on the ensemble output.
- **Feature Impact Bar Chart** — Top 5 input features ranked by normalized absolute value, used as a proxy for input-level contribution.
- **Model Performance Table** — Full metrics table (Accuracy, Precision, Recall, F1, ROC-AUC) loaded from `final_results.csv`.

---

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/heart-disease-prediction.git
cd heart-disease-prediction

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt

# Run the application
streamlit run main.py
```

> The application expects trained model weights and preprocessor artifacts (`scaler.pkl`, `poly.pkl`, `label_encoders.pkl`, `X_train.npy`, and PyTorch `.pt` model files) to be present in the project root. Run the training notebook/script first to generate these artifacts.

---

## Project Structure

```
heart-disease-prediction/
├── main.py                          # Streamlit entry point and navigation hub
├── pages/
│   ├── page1_intro.py               # System overview, architecture description, performance table
│   ├── page2_predict.py             # Prediction interface; model definitions and inference pipeline
│   └── page3_thanks.py              # Acknowledgments
├── HeartDisease_without_outlier.xlsx # Cleaned dataset (outliers removed)
├── final_results.csv                # Model evaluation metrics table
├── scaler.pkl                       # Fitted StandardScaler
├── poly.pkl                         # Fitted PolynomialFeatures transformer
├── label_encoders.pkl               # Fitted LabelEncoders per categorical feature
├── X_train.npy                      # Saved training feature array (used to infer input dimension)
├── *.pt                             # PyTorch model state dicts for each architecture
└── requirements.txt                 # Python dependencies
```

---

## Deployment

The application is built with Streamlit and can be deployed on any platform that supports Python web applications.

**Streamlit Community Cloud (recommended for quick deployment)**

1. Push the repository to GitHub (include all artifact files or provide a training script).
2. Connect the repository to [Streamlit Community Cloud](https://streamlit.io/cloud).
3. Set the main file path to `main.py`.
4. Deploy.

**Docker**

```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "main.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

**Note:** All inference is CPU-bound. GPU is not required for serving.

---

## Future Enhancements

- Replace the proxy-based feature impact display with SHAP values computed from the meta-model or base models for attribution that is grounded in model internals rather than raw input magnitudes.
- Add cross-validation during base model training rather than a single train/validation split.
- Expose a REST API endpoint (FastAPI) alongside the Streamlit UI to support programmatic integration.
- Implement TabNet's native sequential attention output as an interpretability signal rather than treating it identically to other architectures.
- Add data drift monitoring to flag input distributions that fall outside the training range.
- Provide a batch prediction mode accepting CSV uploads for multi-patient analysis.

---

## Contributors

| Name | Role |
|---|---|
| [Your Name] | Data Science, Model Development, Application Engineering |

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## Contact

For questions or collaboration inquiries, open an issue on the repository or reach out via GitHub.
