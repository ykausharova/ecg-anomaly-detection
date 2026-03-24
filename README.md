# ECG Anomaly Detection

Detecting cardiac arrhythmias in ECG signals using two different approaches — an unsupervised 1D Convolutional Autoencoder and a supervised Random Forest classifier — and comparing their performance.

---

## Overview

In real clinical settings, labeled anomaly data is often scarce or expensive to collect. This project explores what happens when you try to detect arrhythmias **without ever showing the model what an arrhythmia looks like** (autoencoder), and compares it against a model that has full access to labeled data (Random Forest).

The comparison reveals a fundamental tradeoff in ML system design that goes beyond this dataset.

---

## Dataset

[MIT-BIH Arrhythmia Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) — preprocessed version by shayanfazeli on Kaggle.

| Class | Type | Train samples |
|-------|------|--------------|
| 0 | Normal | 72,471 |
| 1 | Arrhythmia S | 2,223 |
| 2 | Arrhythmia V | 5,788 |
| 3 | Arrhythmia F | 641 |
| 4 | Arrhythmia Q | 6,431 |

Each row represents one heartbeat — 187 time-series values + 1 label column.

![Sample heartbeats per class](images/sample_beats.png)

---

## Approach

### 1. Unsupervised — 1D Convolutional Autoencoder
Trained **only on Normal beats (class 0)**. The autoencoder learns to reconstruct healthy ECG patterns. At inference time, beats with high reconstruction error are flagged as anomalies — the model fails to reconstruct patterns it has never seen.

Architecture: `Conv1d → MaxPool1d` × 3 (encoder) + `ConvTranspose1d → Upsample` × 3 (decoder)

### 2. Supervised — Random Forest
Trained on **all labeled classes**. An ensemble of 100 decision trees that directly learns to distinguish between Normal and arrhythmia types. Serves as an upper-bound baseline — represents what's achievable when labeled anomaly data is available.

---

## Results

![Comparison chart](images/comparison.png)

| Model | Precision | Recall | F1 Score |
|-------|-----------|--------|----------|
| Autoencoder | 0.098 | 0.026 | 0.041 |
| Random Forest | 0.996 | 0.866 | 0.926 |

### Random Forest — per class

![Confusion matrix](images/confusion_matrix.png)

---

## Why the Autoencoder Struggles

The autoencoder approach works best when anomalies are **more complex** than normal data (e.g. industrial defect detection, where a defective surface is irregular and hard to reconstruct). In this dataset the opposite is true — several arrhythmia types (classes 2, 3, 4) have simpler, flatter signals than Normal beats, which have a sharp R-peak. The model reconstructs these anomalies easily, making reconstruction error an unreliable anomaly signal.

Class 1 behaves as expected (higher reconstruction error than Normal), confirming the approach is not fundamentally broken — just poorly suited for this particular dataset.

This is a dataset-level limitation, not a model implementation issue.

---

## Project Structure

```
ecg-anomaly-detection/
├── ecg-anomaly-detection.ipynb   # Main notebook
├── images/                        # Plots for README
├── requirements.txt               
├── .python-version                # Python 3.12
└── README.md
```

---

## Setup

```bash
# Clone the repo
git clone https://github.com/yourusername/ecg-anomaly-detection.git
cd ecg-anomaly-detection

# Install dependencies
pip install -r requirements.txt

# Download dataset from Kaggle and place mitbih_train.csv and mitbih_test.csv in the project folder
# https://www.kaggle.com/datasets/shayanfazeli/heartbeat

# Open notebook
jupyter notebook ecg-anomaly-detection.ipynb
```

---

## Future Improvements

- Apply SMOTE oversampling to improve recall on minority classes (1 and 3)
- R-peak alignment preprocessing to make reconstruction errors more meaningful across classes
- Explore LSTM-based autoencoder to better capture temporal dependencies in ECG signals

---

## Tech Stack

`Python 3.12` · `PyTorch` · `scikit-learn` · `pandas` · `numpy` · `matplotlib`