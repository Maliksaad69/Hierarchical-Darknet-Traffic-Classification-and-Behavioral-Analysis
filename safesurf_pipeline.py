"""
SafeSurf 3-Layer Hierarchical Inference Pipeline.

Architecture (matching hirarchy.png):
  Layer 1: Binary Classification   -> Normal vs Darknet
  Layer 2: Darknet Technology      -> FreeNet, I2P, Tor, ZeroNet
  Layer 3: Behavioral Analysis     -> Technology-specific activity classification
"""

import os
from typing import Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd


TECH_TO_LAYER3_KEY = {
    "Freenet": "freenet",
    "I2P": "i2p",
    "Tor": "tor",
    "VPN": "vpn",
    "Zeronet": "zeronet",
}


class SafeSurfInferencePipeline:
    """End-to-end 3-layer inference pipeline for SafeSurf network traffic flows."""

    def __init__(self, models_dir: str = "models") -> None:
        self.models_dir = models_dir
        self.layer1 = self._load_artifact("layer1_binary.joblib")
        self.layer2 = self._load_artifact("layer2_darknet_type.joblib")
        self.layer3: Dict[str, dict] = {
            "freenet": self._load_artifact("layer3_freenet.joblib"),
            "i2p": self._load_artifact("layer3_i2p.joblib"),
            "tor": self._load_artifact("layer3_tor.joblib"),
            "vpn": self._load_artifact("layer3_vpn.joblib"),
            "zeronet": self._load_artifact("layer3_zeronet.joblib"),
        }
        self.feature_names: List[str] = self.layer1["feature_names"]

    def _load_artifact(self, filename: str) -> dict:
        path = os.path.join(self.models_dir, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required model artifact not found: {path}")
        return joblib.load(path)

    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate, align, and sanitize the 79 numeric input features."""
        missing = [c for c in self.feature_names if c not in df.columns]
        if missing:
            raise ValueError(
                f"Input DataFrame is missing {len(missing)} required feature(s): {missing[:10]}"
            )
        X = df[self.feature_names].copy()
        for col in X.columns:
            if not pd.api.types.is_numeric_dtype(X[col]):
                X[col] = pd.to_numeric(X[col], errors="coerce")
        X.replace([np.inf, -np.inf], np.nan, inplace=True)
        return X

    @staticmethod
    def _predict_with_confidence(artifact: dict, X: pd.DataFrame):
        """Return decoded string labels and max predicted class probabilities."""
        pipe = artifact["pipeline"]
        le = artifact["label_encoder"]
        pred_idx = pipe.predict(X)
        labels = le.inverse_transform(pred_idx)
        if hasattr(pipe, "predict_proba"):
            probs = pipe.predict_proba(X).max(axis=1)
        else:
            probs = np.full(len(X), np.nan)
        return labels, probs

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run hierarchical 3-layer inference on a DataFrame of network flows.

        Returns a DataFrame indexed like `df` with columns:
          - layer1_prediction, layer1_confidence
          - layer2_prediction, layer2_confidence
          - layer3_prediction, layer3_confidence
        """
        if len(df) == 0:
            return pd.DataFrame(
                columns=[
                    "layer1_prediction",
                    "layer1_confidence",
                    "layer2_prediction",
                    "layer2_confidence",
                    "layer3_prediction",
                    "layer3_confidence",
                ],
                index=df.index,
            )

        X = self.prepare_features(df)
        n = len(X)

        l1_pred, l1_conf = self._predict_with_confidence(self.layer1, X)

        l2_pred = np.full(n, None, dtype=object)
        l2_conf = np.full(n, np.nan, dtype=float)
        l3_pred = np.full(n, None, dtype=object)
        l3_conf = np.full(n, np.nan, dtype=float)

        darknet_mask = l1_pred == "Darknet"
        if np.any(darknet_mask):
            X_dark = X.iloc[darknet_mask]
            d_pred, d_conf = self._predict_with_confidence(self.layer2, X_dark)
            l2_pred[darknet_mask] = d_pred
            l2_conf[darknet_mask] = d_conf

            dark_indices = np.where(darknet_mask)[0]
            for tech_label in np.unique(d_pred):
                tech_submask = d_pred == tech_label
                target_indices = dark_indices[tech_submask]
                key = TECH_TO_LAYER3_KEY.get(tech_label)
                if key is None or key not in self.layer3:
                    l3_pred[target_indices] = "Behavior Dataset Not Available"
                    continue
                b_pred, b_conf = self._predict_with_confidence(
                    self.layer3[key], X.iloc[target_indices]
                )
                l3_pred[target_indices] = b_pred
                l3_conf[target_indices] = b_conf

        return pd.DataFrame(
            {
                "layer1_prediction": l1_pred,
                "layer1_confidence": np.round(l1_conf, 4),
                "layer2_prediction": l2_pred,
                "layer2_confidence": np.round(l2_conf, 4),
                "layer3_prediction": l3_pred,
                "layer3_confidence": np.round(l3_conf, 4),
            },
            index=df.index,
        )

    def predict_single(self, sample: Union[dict, pd.Series]) -> Dict[str, Optional[object]]:
        """Run 3-layer inference on a single flow record (dict or Series)."""
        df_one = pd.DataFrame([sample])
        res = self.predict(df_one).iloc[0].to_dict()
        # Convert numpy types / NaN to clean Python types
        return {
            k: (None if pd.isna(v) else (float(v) if isinstance(v, (np.floating, float)) else v))
            for k, v in res.items()
        }

    def describe_models(self) -> pd.DataFrame:
        """Return a summary DataFrame of all loaded models and their test metrics."""
        artifacts = [self.layer1, self.layer2] + list(self.layer3.values())
        rows = []
        for art in artifacts:
            m = art["metrics"]
            rows.append(
                {
                    "Name": art["name"],
                    "Layer": art["layer"],
                    "Model": art["model_class"],
                    "Class Weighting": art["class_weighting"],
                    "Classes": ", ".join(art["classes"]),
                    "Accuracy": m["accuracy"],
                    "Macro-F1": m["macro_f1"],
                    "Weighted-F1": m["weighted_f1"],
                    "ROC-AUC": m["roc_auc"],
                }
            )
        return pd.DataFrame(rows)
