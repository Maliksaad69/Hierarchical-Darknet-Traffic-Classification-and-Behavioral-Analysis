# SafeSurf 3-Layer Model Cards & Documentation

- **Project:** SafeSurf Darknet Traffic Classification & Behavioral Analysis
- **Datasets:** `SafeSurf Dataset Layer 1.csv` & `SafeSurf Dataset Layer 2 & 3.csv`
- **Input Feature Count:** 79 numeric flow features
- **Preprocessing Pipeline (per model):** `SimpleImputer(strategy='median')` -> `StandardScaler()`
- **Serialization Format:** `joblib` (compressed level 3)

## Architecture Overview

1. **Layer 1 (`layer1_binary.joblib`)** — Binary classifier distinguishing `Normal` vs `Darknet` traffic.
2. **Layer 2 (`layer2_darknet_type.joblib`)** — Multiclass classifier identifying Darknet technology (`Freenet`, `I2P`, `Tor`, `VPN`, `Zeronet`).
3. **Layer 3 (`layer3_*.joblib`)** — Technology-specific behavioral classifiers (`freenet`, `i2p`, `tor`, `vpn`, `zeronet`) predicting user activity.

## Summary Table

| Model File | Layer | Classifier | Class Weighting | Train Rows | Test Rows | Accuracy | Macro-F1 | Weighted-F1 | ROC-AUC |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `layer1_binary.joblib` | Layer 1 — Binary Classification (Normal vs Darknet) | `HistGradientBoostingClassifier` | `balanced` | 126,920 | 31,730 | 0.9882 | 0.9882 | 0.9882 | 0.9993 |
| `layer2_darknet_type.joblib` | Layer 2 — Darknet Technology Classification | `HistGradientBoostingClassifier` | `balanced` | 62,284 | 15,571 | 0.9448 | 0.9379 | 0.9458 | N/A |
| `layer3_freenet.joblib` | Layer 3 — Freenet Behavioral Analysis | `HistGradientBoostingClassifier` | `balanced` | 20,897 | 5,225 | 0.6335 | 0.5469 | 0.6462 | N/A |
| `layer3_i2p.joblib` | Layer 3 — I2P Behavioral Analysis | `HistGradientBoostingClassifier` | `balanced` | 13,848 | 3,462 | 0.7415 | 0.6885 | 0.7466 | N/A |
| `layer3_tor.joblib` | Layer 3 — Tor Behavioral Analysis | `HistGradientBoostingClassifier` | `balanced` | 9,645 | 2,412 | 0.6845 | 0.6379 | 0.6927 | N/A |
| `layer3_vpn.joblib` | Layer 3 — VPN Behavioral Analysis | `HistGradientBoostingClassifier` | `balanced` | 2,079 | 520 | 0.8885 | 0.7464 | 0.8905 | N/A |
| `layer3_zeronet.joblib` | Layer 3 — ZeroNet Behavioral Analysis | `HistGradientBoostingClassifier` | `balanced` | 15,813 | 3,954 | 0.9117 | 0.8492 | 0.9129 | N/A |

## Detailed Model Cards

### `layer1_binary` — Layer 1 — Binary Classification (Normal vs Darknet)

- **Artifact:** `models/layer1_binary.joblib`
- **Estimator:** `HistGradientBoostingClassifier`
- **Class Weighting:** `balanced`
- **Classes (2):** `Darknet, Normal`
- **Train / Test Split:** 126,920 / 31,730 (80/20 stratified, `random_state=42`)
- **Training Time:** 73.1s
- **Trained At (UTC):** `2026-12-16T14:51:42.088413+00:00` (`scikit-learn 1.9.1`)

**Per-Class Evaluation Metrics (Test Set):**

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `Darknet` | 0.9857 | 0.9903 | 0.9880 | 15,571 |
| `Normal` | 0.9906 | 0.9861 | 0.9884 | 16,159 |

### `layer2_darknet_type` — Layer 2 — Darknet Technology Classification

- **Artifact:** `models/layer2_darknet_type.joblib`
- **Estimator:** `HistGradientBoostingClassifier`
- **Class Weighting:** `balanced`
- **Classes (5):** `Freenet, I2P, Tor, VPN, Zeronet`
- **Train / Test Split:** 62,284 / 15,571 (80/20 stratified, `random_state=42`)
- **Training Time:** 72.45s
- **Trained At (UTC):** `2026-12-16T14:52:55.394636+00:00` (`scikit-learn 1.9.1`)

**Per-Class Evaluation Metrics (Test Set):**

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `Freenet` | 0.9938 | 0.9548 | 0.9739 | 5,224 |
| `I2P` | 0.9371 | 0.9206 | 0.9287 | 3,462 |
| `Tor` | 0.8212 | 0.9270 | 0.8709 | 2,412 |
| `VPN` | 0.9312 | 0.9635 | 0.9471 | 520 |
| `Zeronet` | 0.9769 | 0.9613 | 0.9690 | 3,953 |

### `layer3_freenet` — Layer 3 — Freenet Behavioral Analysis

- **Artifact:** `models/layer3_freenet.joblib`
- **Estimator:** `HistGradientBoostingClassifier`
- **Class Weighting:** `balanced`
- **Classes (5):** `Browsing, Chat, Email, FTP, Video`
- **Train / Test Split:** 20,897 / 5,225 (80/20 stratified, `random_state=42`)
- **Training Time:** 36.53s
- **Trained At (UTC):** `2026-12-16T14:53:32.611850+00:00` (`scikit-learn 1.9.1`)

**Per-Class Evaluation Metrics (Test Set):**

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `Browsing` | 0.8488 | 0.5617 | 0.6760 | 2,309 |
| `Chat` | 0.2068 | 0.6489 | 0.3136 | 94 |
| `Email` | 0.3587 | 0.4892 | 0.4139 | 511 |
| `FTP` | 0.6868 | 0.7428 | 0.7137 | 1,532 |
| `Video` | 0.5382 | 0.7240 | 0.6174 | 779 |

### `layer3_i2p` — Layer 3 — I2P Behavioral Analysis

- **Artifact:** `models/layer3_i2p.joblib`
- **Estimator:** `HistGradientBoostingClassifier`
- **Class Weighting:** `balanced`
- **Classes (5):** `Browsing, Chat, Email, FTP, P2P`
- **Train / Test Split:** 13,848 / 3,462 (80/20 stratified, `random_state=42`)
- **Training Time:** 77.77s
- **Trained At (UTC):** `2026-12-16T14:54:50.785458+00:00` (`scikit-learn 1.9.1`)

**Per-Class Evaluation Metrics (Test Set):**

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `Browsing` | 0.8635 | 0.8516 | 0.8575 | 869 |
| `Chat` | 0.4016 | 0.5829 | 0.4755 | 175 |
| `Email` | 0.6802 | 0.6189 | 0.6481 | 433 |
| `FTP` | 0.6221 | 0.7388 | 0.6755 | 762 |
| `P2P` | 0.8498 | 0.7310 | 0.7859 | 1,223 |

### `layer3_tor` — Layer 3 — Tor Behavioral Analysis

- **Artifact:** `models/layer3_tor.joblib`
- **Estimator:** `HistGradientBoostingClassifier`
- **Class Weighting:** `balanced`
- **Classes (8):** `Audio, Browsing, Chat, Email, FTP, P2P, VOIP, Video`
- **Train / Test Split:** 9,645 / 2,412 (80/20 stratified, `random_state=42`)
- **Training Time:** 28.46s
- **Trained At (UTC):** `2026-12-16T14:55:19.876888+00:00` (`scikit-learn 1.9.1`)

**Per-Class Evaluation Metrics (Test Set):**

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `Audio` | 0.6866 | 0.6367 | 0.6607 | 289 |
| `Browsing` | 0.8859 | 0.7191 | 0.7939 | 648 |
| `Chat` | 0.3608 | 0.5700 | 0.4419 | 100 |
| `Email` | 0.4366 | 0.6200 | 0.5124 | 100 |
| `FTP` | 0.7716 | 0.6891 | 0.7280 | 402 |
| `P2P` | 0.5556 | 0.6417 | 0.5955 | 187 |
| `VOIP` | 0.7391 | 0.6611 | 0.6979 | 180 |
| `Video` | 0.6289 | 0.7233 | 0.6728 | 506 |

### `layer3_vpn` — Layer 3 — VPN Behavioral Analysis

- **Artifact:** `models/layer3_vpn.joblib`
- **Estimator:** `HistGradientBoostingClassifier`
- **Class Weighting:** `balanced`
- **Classes (5):** `Audio, Chat, FTP, VOIP, Video`
- **Train / Test Split:** 2,079 / 520 (80/20 stratified, `random_state=42`)
- **Training Time:** 12.39s
- **Trained At (UTC):** `2026-12-16T14:55:32.723639+00:00` (`scikit-learn 1.9.1`)

**Per-Class Evaluation Metrics (Test Set):**

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `Audio` | 0.9813 | 0.9735 | 0.9774 | 377 |
| `Chat` | 0.4872 | 0.5135 | 0.5000 | 37 |
| `FTP` | 1.0000 | 0.8095 | 0.8947 | 21 |
| `VOIP` | 0.6857 | 0.7273 | 0.7059 | 33 |
| `Video` | 0.6364 | 0.6731 | 0.6542 | 52 |

### `layer3_zeronet` — Layer 3 — ZeroNet Behavioral Analysis

- **Artifact:** `models/layer3_zeronet.joblib`
- **Estimator:** `HistGradientBoostingClassifier`
- **Class Weighting:** `balanced`
- **Classes (7):** `Audio, Browsing, Chat, Email, FTP, P2P, Video`
- **Train / Test Split:** 15,813 / 3,954 (80/20 stratified, `random_state=42`)
- **Training Time:** 46.12s
- **Trained At (UTC):** `2026-12-16T14:56:19.606740+00:00` (`scikit-learn 1.9.1`)

**Per-Class Evaluation Metrics (Test Set):**

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `Audio` | 0.7937 | 0.8762 | 0.8329 | 202 |
| `Browsing` | 0.9745 | 0.9482 | 0.9612 | 2,298 |
| `Chat` | 0.8123 | 0.8893 | 0.8491 | 253 |
| `Email` | 0.7168 | 0.7425 | 0.7294 | 167 |
| `FTP` | 0.8994 | 0.8745 | 0.8868 | 542 |
| `P2P` | 0.7857 | 0.8534 | 0.8182 | 232 |
| `Video` | 0.8571 | 0.8769 | 0.8669 | 260 |

## Shared Input Feature Schema (79 Numeric Features)

```text
Src Port, Dst Port, Protocol, Flow Duration, Tot Fwd Pkts, Tot Bwd Pkts, TotLen Fwd Pkts, TotLen Bwd Pkts, Fwd Pkt Len Max, Fwd Pkt Len Min, Fwd Pkt Len Mean, Fwd Pkt Len Std, Bwd Pkt Len Max, Bwd Pkt Len Min, Bwd Pkt Len Mean, Bwd Pkt Len Std, Flow Byts/s, Flow Pkts/s, Flow IAT Mean, Flow IAT Std, Flow IAT Max, Flow IAT Min, Fwd IAT Tot, Fwd IAT Mean, Fwd IAT Std, Fwd IAT Max, Fwd IAT Min, Bwd IAT Tot, Bwd IAT Mean, Bwd IAT Std, Bwd IAT Max, Bwd IAT Min, Fwd PSH Flags, Bwd PSH Flags, Fwd URG Flags, Bwd URG Flags, Fwd Header Len, Bwd Header Len, Fwd Pkts/s, Bwd Pkts/s, Pkt Len Min, Pkt Len Max, Pkt Len Mean, Pkt Len Std, Pkt Len Var, FIN Flag Cnt, SYN Flag Cnt, RST Flag Cnt, PSH Flag Cnt, ACK Flag Cnt, URG Flag Cnt, CWE Flag Count, ECE Flag Cnt, Down/Up Ratio, Pkt Size Avg, Fwd Seg Size Avg, Bwd Seg Size Avg, Fwd Byts/b Avg, Fwd Pkts/b Avg, Fwd Blk Rate Avg, Bwd Byts/b Avg, Bwd Pkts/b Avg, Bwd Blk Rate Avg, Subflow Fwd Pkts, Subflow Fwd Byts, Subflow Bwd Pkts, Subflow Bwd Byts, Init Fwd Win Byts, Init Bwd Win Byts, Fwd Act Data Pkts, Fwd Seg Size Min, Active Mean, Active Std, Active Max, Active Min, Idle Mean, Idle Std, Idle Max, Idle Min
```
