"""
Train and evaluate all 7 models for the 3-layer SafeSurf Darknet Traffic Classification Pipeline
using the updated SafeSurf CSV datasets:
  - SafeSurf Dataset Layer 1.csv      -> Layer 1: Binary Classification (Normal vs Darknet)
  - SafeSurf Dataset Layer 2 & 3.csv  -> Layer 2: Multiclass Classification (Freenet, I2P, Tor, VPN, Zeronet)
                                      -> Layer 3: Behavioral Classification per technology (Freenet, I2P, Tor, VPN, Zeronet)

Saves each trained sklearn Pipeline (SimpleImputer -> StandardScaler -> Classifier) + metadata
into `models/` using joblib, along with `models/model_registry.json` and `models/MODEL_CARDS.md`.
"""

import json
import os
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

RANDOM_STATE = 42
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)


def clean_dataframe(df: pd.DataFrame, label_col: str = "Label") -> pd.DataFrame:
    """Drop duplicates, replace inf/-inf with NaN, and drop unlabeled rows."""
    cleaned = df.drop_duplicates().copy()
    cleaned.replace([np.inf, -np.inf], np.nan, inplace=True)
    cleaned = cleaned.dropna(subset=[label_col]).copy()
    return cleaned


def build_and_train_layer(
    name: str,
    layer: str,
    df: pd.DataFrame,
    label_col: str,
    estimator,
    use_sample_weight: bool = True,
    test_size: float = 0.2,
):
    """Train, evaluate, and package a single layer model."""
    t0 = time.time()
    df_clean = clean_dataframe(df, label_col=label_col)

    X = df_clean.select_dtypes(include=np.number).copy()
    feature_names = list(X.columns)

    le = LabelEncoder()
    y = le.fit_transform(df_clean[label_col].values)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )

    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", estimator),
        ]
    )

    fit_params = {}
    if use_sample_weight:
        fit_params["classifier__sample_weight"] = compute_sample_weight("balanced", y_train)

    pipeline.fit(X_train, y_train, **fit_params)
    train_time = round(time.time() - t0, 2)

    y_pred = pipeline.predict(X_test)
    acc = round(float(accuracy_score(y_test, y_pred)), 4)
    macro_f1 = round(float(f1_score(y_test, y_pred, average="macro")), 4)
    weighted_f1 = round(float(f1_score(y_test, y_pred, average="weighted")), 4)
    macro_prec = round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4)
    macro_rec = round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4)

    roc_auc = None
    if len(le.classes_) == 2 and hasattr(pipeline, "predict_proba"):
        pos_idx = list(le.classes_).index("Darknet") if "Darknet" in le.classes_ else 1
        y_prob = pipeline.predict_proba(X_test)[:, pos_idx]
        y_true_bin = (y_test == pos_idx).astype(int)
        roc_auc = round(float(roc_auc_score(y_true_bin, y_prob)), 4)

    report = classification_report(
        y_test, y_pred, target_names=list(le.classes_), output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred).tolist()

    artifact = {
        "name": name,
        "layer": layer,
        "pipeline": pipeline,
        "label_encoder": le,
        "classes": list(le.classes_),
        "feature_names": feature_names,
        "metrics": {
            "accuracy": acc,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "macro_precision": macro_prec,
            "macro_recall": macro_rec,
            "roc_auc": roc_auc,
        },
        "classification_report": report,
        "confusion_matrix": cm,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_time_sec": train_time,
        "model_class": type(estimator).__name__,
        "model_params": estimator.get_params(),
        "class_weighting": "balanced" if use_sample_weight else "none",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
    }

    out_path = os.path.join(MODELS_DIR, f"{name}.joblib")
    joblib.dump(artifact, out_path, compress=3)

    print(
        f"[{layer}] {name:22s} | model={type(estimator).__name__:30s} | "
        f"acc={acc:.4f} | macro_f1={macro_f1:.4f} | weighted_f1={weighted_f1:.4f} | "
        f"time={train_time:.2f}s -> {out_path}"
    )
    return artifact


def generate_model_cards(registry: dict, out_path: str) -> None:
    """Write human-readable MODEL_CARDS.md from the model registry."""
    lines = [
        "# SafeSurf 3-Layer Model Cards & Documentation",
        "",
        f"- **Project:** {registry['project']}",
        "- **Datasets:** `SafeSurf Dataset Layer 1.csv` & `SafeSurf Dataset Layer 2 & 3.csv`",
        f"- **Input Feature Count:** {registry['num_features']} numeric flow features",
        "- **Preprocessing Pipeline (per model):** `SimpleImputer(strategy='median')` -> `StandardScaler()`",
        "- **Serialization Format:** `joblib` (compressed level 3)",
        "",
        "## Architecture Overview",
        "",
        "1. **Layer 1 (`layer1_binary.joblib`)** — Binary classifier distinguishing `Normal` vs `Darknet` traffic.",
        "2. **Layer 2 (`layer2_darknet_type.joblib`)** — Multiclass classifier identifying Darknet technology (`Freenet`, `I2P`, `Tor`, `VPN`, `Zeronet`).",
        "3. **Layer 3 (`layer3_*.joblib`)** — Technology-specific behavioral classifiers (`freenet`, `i2p`, `tor`, `vpn`, `zeronet`) predicting user activity.",
        "",
        "## Summary Table",
        "",
        "| Model File | Layer | Classifier | Class Weighting | Train Rows | Test Rows | Accuracy | Macro-F1 | Weighted-F1 | ROC-AUC |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for m in registry["models"]:
        met = m["metrics"]
        roc = f"{met['roc_auc']:.4f}" if met["roc_auc"] is not None else "N/A"
        lines.append(
            f"| `{m['name']}.joblib` | {m['layer']} | `{m['model_class']}` | `{m['class_weighting']}` | "
            f"{m['train_samples']:,} | {m['test_samples']:,} | {met['accuracy']:.4f} | "
            f"{met['macro_f1']:.4f} | {met['weighted_f1']:.4f} | {roc} |"
        )

    lines.extend(["", "## Detailed Model Cards", ""])

    for m in registry["models"]:
        lines.extend([
            f"### `{m['name']}` — {m['layer']}",
            "",
            f"- **Artifact:** `models/{m['name']}.joblib`",
            f"- **Estimator:** `{m['model_class']}`",
            f"- **Class Weighting:** `{m['class_weighting']}`",
            f"- **Classes ({len(m['classes'])}):** `{', '.join(m['classes'])}`",
            f"- **Train / Test Split:** {m['train_samples']:,} / {m['test_samples']:,} (80/20 stratified, `random_state=42`)",
            f"- **Training Time:** {m['train_time_sec']}s",
            f"- **Trained At (UTC):** `{m['trained_at_utc']}` (`scikit-learn {m['sklearn_version']}`)",
            "",
            "**Per-Class Evaluation Metrics (Test Set):**",
            "",
            "| Class | Precision | Recall | F1-Score | Support |",
            "|---|---:|---:|---:|---:|",
        ])
        cr = m["classification_report"]
        for cls in m["classes"]:
            c = cr[cls]
            lines.append(
                f"| `{cls}` | {c['precision']:.4f} | {c['recall']:.4f} | {c['f1-score']:.4f} | {int(c['support']):,} |"
            )
        lines.append("")

    lines.extend([
        "## Shared Input Feature Schema (79 Numeric Features)",
        "",
        "```text",
        ", ".join(registry["feature_names"]),
        "```",
        "",
    ])

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    print("Loading SafeSurf Dataset Layer 1.csv ...")
    df_l1 = pd.read_csv("SafeSurf Dataset Layer 1.csv", low_memory=False)
    print("Loading SafeSurf Dataset Layer 2 & 3.csv ...")
    df_l23 = pd.read_csv("SafeSurf Dataset Layer 2 & 3.csv", low_memory=False)

    specs = [
        dict(
            name="layer1_binary",
            layer="Layer 1 — Binary Classification (Normal vs Darknet)",
            df=df_l1,
            label_col="Label",
            estimator=HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            use_sample_weight=True,
        ),
        dict(
            name="layer2_darknet_type",
            layer="Layer 2 — Darknet Technology Classification",
            df=df_l23,
            label_col="Label",
            estimator=HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            use_sample_weight=True,
        ),
        dict(
            name="layer3_freenet",
            layer="Layer 3 — Freenet Behavioral Analysis",
            df=df_l23[df_l23["Label"] == "Freenet"],
            label_col="Label_2",
            estimator=HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            use_sample_weight=True,
        ),
        dict(
            name="layer3_i2p",
            layer="Layer 3 — I2P Behavioral Analysis",
            df=df_l23[df_l23["Label"] == "I2P"],
            label_col="Label_2",
            estimator=HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            use_sample_weight=True,
        ),
        dict(
            name="layer3_tor",
            layer="Layer 3 — Tor Behavioral Analysis",
            df=df_l23[df_l23["Label"] == "Tor"],
            label_col="Label_2",
            estimator=HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            use_sample_weight=True,
        ),
        dict(
            name="layer3_vpn",
            layer="Layer 3 — VPN Behavioral Analysis",
            df=df_l23[df_l23["Label"] == "VPN"],
            label_col="Label_2",
            estimator=HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            use_sample_weight=True,
        ),
        dict(
            name="layer3_zeronet",
            layer="Layer 3 — ZeroNet Behavioral Analysis",
            df=df_l23[df_l23["Label"] == "Zeronet"],
            label_col="Label_2",
            estimator=HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            use_sample_weight=True,
        ),
    ]

    artifacts = []
    feature_sets = []
    for spec in specs:
        art = build_and_train_layer(**spec)
        artifacts.append(art)
        feature_sets.append(tuple(art["feature_names"]))

    assert len(set(feature_sets)) == 1, "Feature mismatch across datasets!"
    print(f"\nAll 7 models share the exact same {len(feature_sets[0])} numeric features.")

    registry = {
        "project": "SafeSurf Darknet Traffic Classification & Behavioral Analysis",
        "num_features": len(feature_sets[0]),
        "feature_names": list(feature_sets[0]),
        "models": [
            {k: v for k, v in art.items() if k not in ("pipeline", "label_encoder")}
            for art in artifacts
        ],
    }
    reg_path = os.path.join(MODELS_DIR, "model_registry.json")
    with open(reg_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)
    print(f"Saved registry -> {reg_path}")

    cards_path = os.path.join(MODELS_DIR, "MODEL_CARDS.md")
    generate_model_cards(registry, cards_path)
    print(f"Generated -> {cards_path}")


if __name__ == "__main__":
    main()
