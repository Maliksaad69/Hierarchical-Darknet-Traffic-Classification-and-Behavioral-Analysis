"""
Simulate network traffic flows and run 3-layer SafeSurf inference.

Demonstrates both:
  1. Single-flow (real-time stream) inference using `predict_single(features_dict)`
  2. Batch inference using `predict(features_df)`

Usage:
  python simulate_traffic_inference.py
  python simulate_traffic_inference.py --mode synthetic --count 10
  python simulate_traffic_inference.py --mode dataset --count 15
"""

import argparse
from typing import Dict, List

import numpy as np
import pandas as pd

from safesurf_pipeline import SafeSurfInferencePipeline


def simulate_from_datasets(
    feature_names: List[str], count: int = 12, seed: int = 42
) -> pd.DataFrame:
    """
    Build a simulated traffic batch by sampling unlabeled feature rows
    across Normal, Freenet, I2P, Tor, VPN, and Zeronet traffic.
    """
    rng = np.random.default_rng(seed)

    df_l1 = pd.read_csv("SafeSurf Dataset Layer 1.csv", low_memory=False)
    df_normal = df_l1[df_l1["Label"] == "Normal"]
    n_normal = max(1, count // 3)
    normal_idx = rng.choice(len(df_normal), size=min(n_normal, len(df_normal)), replace=False)
    frames = [df_normal.iloc[normal_idx][feature_names]]

    df_l23 = pd.read_csv("SafeSurf Dataset Layer 2 & 3.csv", low_memory=False)
    techs = ["Freenet", "I2P", "Tor", "VPN", "Zeronet"]
    remaining = max(len(techs), count - len(frames[0]))
    per_tech = max(1, remaining // len(techs))
    for tech in techs:
        sub = df_l23[df_l23["Label"] == tech]
        idx = rng.choice(len(sub), size=min(per_tech, len(sub)), replace=False)
        frames.append(sub.iloc[idx][feature_names])

    simulated = pd.concat(frames, ignore_index=True)
    # Shuffle row order to simulate a live mixed traffic stream
    simulated = simulated.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return simulated


def simulate_synthetic_features(
    pipeline: SafeSurfInferencePipeline, count: int = 10, seed: int = 42
) -> pd.DataFrame:
    """
    Generate purely synthetic 79-feature network flow records (no CSVs required)
    using the Layer 1 imputer medians and scaler standard deviations as realistic baselines.
    """
    rng = np.random.default_rng(seed)
    l1_pipe = pipeline.layer1["pipeline"]
    medians = l1_pipe.named_steps["imputer"].statistics_
    scales = l1_pipe.named_steps["scaler"].scale_

    rows: List[Dict[str, float]] = []
    for i in range(count):
        # Perturb around realistic baseline traffic statistics
        noise_scale = 0.25 if i % 2 == 0 else 1.5
        vec = medians + rng.normal(0.0, noise_scale, size=len(medians)) * np.minimum(scales, 1e4)
        # Keep non-negative flow metrics non-negative where medians >= 0
        vec = np.where(medians >= 0, np.maximum(vec, 0.0), vec)
        rows.append(dict(zip(pipeline.feature_names, vec)))

    return pd.DataFrame(rows)


def format_flow_log(flow_id: int, res: dict) -> str:
    """Format a single 3-layer prediction into a readable traffic alert line."""
    l1 = res["layer1_prediction"]
    l1_c = res["layer1_confidence"]
    if l1 == "Normal":
        return f"[FLOW {flow_id:02d}] Layer 1: {l1:<7s} (conf={l1_c:.4f}) -> Allowed"

    l2 = res["layer2_prediction"]
    l2_c = res["layer2_confidence"]
    l3 = res["layer3_prediction"]
    l3_c = res["layer3_confidence"]
    l3_conf_str = f"{l3_c:.4f}" if l3_c is not None else "N/A"
    return (
        f"[FLOW {flow_id:02d}] Layer 1: {l1:<7s} (conf={l1_c:.4f}) "
        f"| Layer 2: {l2:<7s} (conf={l2_c:.4f}) "
        f"| Layer 3: {str(l3):<10s} (conf={l3_conf_str})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate network traffic inference with SafeSurf 3-layer pipeline.")
    parser.add_argument(
        "--mode",
        choices=["dataset", "synthetic"],
        default="dataset",
        help="Traffic simulation source: 'dataset' (unlabeled samples from CSVs) or 'synthetic' (generated features).",
    )
    parser.add_argument("--count", type=int, default=12, help="Number of traffic flows to simulate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()

    print("Loading SafeSurf 3-layer inference pipeline from models/ ...")
    pipeline = SafeSurfInferencePipeline(models_dir="models")

    if args.mode == "dataset":
        traffic_df = simulate_from_datasets(pipeline.feature_names, count=args.count, seed=args.seed)
    else:
        traffic_df = simulate_synthetic_features(pipeline, count=args.count, seed=args.seed)

    print(f"\n--- Simulating {len(traffic_df)} Incoming Network Flows ({args.mode} mode) ---")
    for idx, row in traffic_df.iterrows():
        result = pipeline.predict_single(row.to_dict())
        print(format_flow_log(idx + 1, result))

    print("\n--- Batch Inference Summary ---")
    batch_results = pipeline.predict(traffic_df)
    print("Layer 1 counts:", batch_results["layer1_prediction"].value_counts().to_dict())
    darknet_rows = batch_results[batch_results["layer1_prediction"] == "Darknet"]
    if len(darknet_rows) > 0:
        print("Layer 2 counts:", darknet_rows["layer2_prediction"].value_counts().to_dict())
        print("Layer 3 counts:", darknet_rows["layer3_prediction"].value_counts().to_dict())


if __name__ == "__main__":
    main()
