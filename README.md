# Digital Twin - Predictive Maintenance

This repository contains a comprehensive predictive maintenance solution using deep learning and digital twin concepts. The project analyzes high-frequency vibration data (40kHz) from industrial gearboxes to monitor health, detect anomalies, and predict Remaining Useful Life (RUL).

## Features

- **Autoencoder for Anomaly Detection**: Unsupervised learning model that reconstructs normal vibration signals and flags deviations (anomalies) through elevated reconstruction error.
- **Physics-Informed Neural Network (PINN) for RUL**: A predictive model taking multi-domain features (time, frequency, statistical) and physics-based constraints to forecast the Remaining Useful Life of machinery.
- **Comprehensive Feature Extraction**: Includes signal processing techniques such as RMS, kurtosis, crest factor, and frequency-domain characteristics (FFT).
- **Executive Dashboard**: Visualizes the current health state, recent anomalies, and predictive trends.
- **Business Metrics**: Translates technical model metrics into actionable business value metrics (downtime saved, ROI).

## Project Structure

- `src/`: Source code
  - `digital-twin-the-best-model.ipynb`: Comprehensive Jupyter Notebook containing EDA, data processing, model training, evaluation, and visualization.
  - `inference.py`: Python script for running the trained models on new data.
- `models/`: Trained model files
  - `autoencoder.keras`: The trained Keras autoencoder model.
  - `pinn.keras`: The trained Physics-Informed Neural Network model.
  - `scaler.joblib`: Scikit-learn scaler for normalizing features.
  - `config.json`: Configuration parameters (e.g., sampling rate, thresholds).
- `images/`: Generated plots and visualizations
  - Contains ROC curves, confusion matrices, signal comparisons, executive dashboards, and more.

## Installation

```bash
pip install numpy scipy scikit-learn tensorflow joblib matplotlib seaborn
```

## Visualizations

### Executive Dashboard
![Executive Dashboard](images/executive_dashboard.png)

### Model Performance
![ROC and PR Curves](images/roc_pr_curves.png)
![Confusion Matrix](images/confusion_matrix.png)

### RUL Prediction
![RUL Prediction](images/rul_prediction.png)

### Signal Analysis
![Envelope Analysis](images/envelope_analysis.png)
![Frequency Comparison](images/frequency_comparison.png)
![Statistical Comparison](images/statistical_comparison.png)

### Business Impact
![Business Metrics](images/business_metrics.png)
