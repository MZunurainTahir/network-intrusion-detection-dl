# 🛡️ Network Intrusion Detection — Isolation Forest vs Autoencoder

An **unsupervised anomaly-detection** project that flags malicious network traffic without ever
training on attack labels — the realistic security scenario, since defenders can't label future
attack types in advance. Two approaches are trained **only on normal traffic** and compared
head-to-head.

## 🎯 Project Overview

| | |
|---|---|
| **Domain** | Cybersecurity — Anomaly Detection (Classic ML vs Deep Learning) |
| **Dataset** | Real **NSL-KDD** — 125,973 train / 22,544 test network connections, 41 features |
| **Models** | Isolation Forest (classical ML) vs. Deep Autoencoder (deep learning) |
| **Result** | Isolation Forest: **85.6% accuracy, AUC 0.940** — Autoencoder: **91.4% accuracy, AUC 0.958** |

## 📁 Repository Structure

```
network-intrusion-detection/
├── notebook.ipynb                    # Full pipeline: EDA → preprocessing → both models → comparison
├── dataset/
│   ├── KDDTrain+.txt                 # Real NSL-KDD training set (125,973 connections)
│   └── KDDTest+.txt                  # Real NSL-KDD test set (22,544 connections)
├── models/
│   ├── autoencoder.keras             # Trained deep autoencoder
│   ├── isolation_forest.pkl          # Trained Isolation Forest
│   ├── preprocessor.pkl              # Fitted ColumnTransformer (scaling + one-hot encoding)
│   ├── thresholds_and_results.pkl    # Chosen thresholds, accuracy, AUC for both models
│   └── training_history.pkl          # Autoencoder loss per epoch
├── outputs/
│   └── visualizations/               # EDA, correlation heatmap, training curve, score
│                                     # distributions, ROC comparison, confusion matrices, PCA
└── README.md
```

## 🔧 Pipeline

1. **Data Loading** — Real NSL-KDD train/test sets with official 41-column schema.
2. **EDA** — Normal vs. attack balance, attack category breakdown (DoS/Probe/R2L/U2R), protocol distribution, feature correlation heatmap.
3. **Preprocessing** — One-hot encode categorical features (`protocol_type`, `service`, `flag`), standardize numeric features.
4. **Training regime** — Both models train **only on the `normal` subset** of the training data — a true anomaly-detection setup, not a supervised classifier.
5. **Model 1: Isolation Forest** — 200 trees, isolates anomalies via random recursive partitioning.
6. **Model 2: Deep Autoencoder** — Dense 64→32→16 (bottleneck)→32→64, trained to reconstruct normal traffic; reconstruction error = anomaly score.
7. **Evaluation** — ROC/AUC comparison, Youden's-J-optimal threshold selection, confusion matrices, score distribution plots, PCA projection of the traffic.

## 🛠️ Tech Stack

TensorFlow / Keras · scikit-learn (IsolationForest, preprocessing, metrics, PCA) · NumPy / Pandas · Matplotlib / Seaborn

## 🚀 Running the Project

```bash
pip install tensorflow scikit-learn numpy pandas matplotlib seaborn
jupyter notebook notebook.ipynb
```

## 📈 Key Finding

The **Autoencoder outperforms Isolation Forest** on this task (AUC 0.958 vs 0.940), and critically
misses far fewer real attacks (44 missed vs. 1,641) — at the cost of a slightly higher false-positive
rate. This mirrors a common real-world trade-off in security tooling: the deep model catches more
threats but needs a well-tuned threshold to keep analyst alert-fatigue manageable.

## 🔮 Possible Extensions

- Break down detection rate **per attack category** (DoS/Probe are easy; R2L/U2R are notoriously hard — worth showing you know this)
- Try a Variational Autoencoder or an LSTM-autoencoder for temporal traffic sequences
- Ensemble the two models' scores
- Evaluate on `KDDTest-21` (the harder NSL-KDD subset, no record correctly classified by all 21 models in the original benchmark study)
- Wrap as a real-time streaming detector

## 🌐 Deploy on Streamlit Cloud

This repo includes `app.py` and `requirements.txt`, ready for [Streamlit Community Cloud](https://streamlit.io/cloud):

1. Push this folder to a GitHub repo.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in, click **New app**.
3. Select the repo, set **Main file path** to `app.py`, and deploy.

Run locally first with:
```bash
pip install -r requirements.txt
streamlit run app.py
```
