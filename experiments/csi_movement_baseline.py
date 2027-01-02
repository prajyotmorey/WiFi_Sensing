"""
ESP32 CSI offline movement-baseline detector
--------------------------------------------
Inputs:
  E3_Empty_Room.csv
  E4_Motion_Room.csv

This is an experimental baseline, not a production detector.
It uses only the ESP32-CSI-Tool's 128 printed CSI integers (64 complex
pairs), filters to the intended transmitter + HT + MCS 3, normalizes
each packet by its median active-bin amplitude, and computes 1 s windows.

Install:
  pip install numpy pandas matplotlib scikit-learn

Run:
  python csi_movement_baseline.py E3_Empty_Room.csv E4_Motion_Room.csv

The threshold is calibrated from the 99th percentile of E3 window features.
Do not treat the reported E4 detection fraction as a validated accuracy:
the recordings are separate sessions and have not been tested across days,
people, rooms, or repeated trials.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

TARGET_MAC = "38:18:2B:8A:63:4C"
WINDOW_SECONDS = 1.0
MIN_PACKETS_PER_WINDOW = 20
EMPTY_QUANTILE = 0.99


def parse_csi(value):
    """Parse signed integers from a CSI_DATA string."""
    return np.asarray(
        [int(v) for v in re.findall(r"-?\d+", str(value))],
        dtype=np.int16
    )


def load_and_filter(csv_path, label):
    # latin1 is used because one uploaded motion CSV contains a non-UTF8 byte.
    df = pd.read_csv(csv_path, encoding="latin1", low_memory=False)

    required = {
        "mac", "sig_mode", "mcs", "local_timestamp", "rssi", "CSI_DATA"
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{csv_path}: missing columns {sorted(missing)}")

    parsed = df["CSI_DATA"].map(parse_csi)
    valid_len = parsed.map(len).eq(128)
    target = (
        df["mac"].astype(str).str.upper().eq(TARGET_MAC)
        & pd.to_numeric(df["sig_mode"], errors="coerce").eq(1)
        & pd.to_numeric(df["mcs"], errors="coerce").eq(3)
        & valid_len
        & pd.to_numeric(df["local_timestamp"], errors="coerce").notna()
    )

    selected = df.loc[target].copy()
    arrays = np.stack(parsed.loc[target].to_numpy())
    # ESP32-CSI-Tool output ordering: imaginary, real for each complex sample.
    pairs = arrays.reshape(-1, 64, 2).astype(np.float64)
    amplitude = np.hypot(pairs[:, :, 0], pairs[:, :, 1])

    timestamps = (
        pd.to_numeric(selected["local_timestamp"], errors="coerce")
        .to_numpy(dtype=float) / 1e6
    )
    rssi = pd.to_numeric(selected["rssi"], errors="coerce").to_numpy(float)

    # Retain bins with nonzero amplitude in at least 95% of selected frames.
    active_bins = (amplitude > 0).mean(axis=0) > 0.95
    amplitude = amplitude[:, active_bins]

    order = np.argsort(timestamps)
    amplitude = amplitude[order]
    timestamps = timestamps[order]
    rssi = rssi[order]

    if len(timestamps) < MIN_PACKETS_PER_WINDOW:
        raise ValueError(f"{label}: insufficient selected packets ({len(timestamps)})")

    return {
        "label": label,
        "amplitude": amplitude,
        "timestamps": timestamps,
        "rssi": rssi,
        "active_bins": np.where(active_bins)[0],
        "raw_rows": len(df),
        "selected_rows": len(timestamps),
        "dropped_or_other_rows": len(df) - len(timestamps),
    }


def make_window_features(data):
    amp = data["amplitude"]
    timestamps = data["timestamps"]
    elapsed = timestamps - timestamps[0]

    # Per-packet normalization reduces common gain / amplitude scaling.
    packet_median = np.median(amp, axis=1, keepdims=True)
    normalized = amp / np.maximum(packet_median, 1e-9)

    rows = []
    starts = np.arange(0, elapsed[-1], WINDOW_SECONDS)
    for start in starts:
        mask = (elapsed >= start) & (elapsed < start + WINDOW_SECONDS)
        count = int(mask.sum())
        if count < MIN_PACKETS_PER_WINDOW:
            continue

        window = normalized[mask]
        per_bin_cv = (
            np.std(window, axis=0, ddof=1)
            / np.maximum(np.mean(window, axis=0), 1e-9)
        )
        # Median across bins is robust to a few unusually noisy bins.
        normalized_cv_pct = float(np.median(per_bin_cv) * 100)

        if len(window) > 1:
            temporal_difference = float(
                np.median(np.mean(np.abs(np.diff(window, axis=0)), axis=1))
            )
        else:
            temporal_difference = np.nan

        rows.append({
            "start_s": float(start),
            "n_packets": count,
            "normalized_cv_pct": normalized_cv_pct,
            "temporal_difference": temporal_difference,
            "mean_rssi_dbm": float(np.mean(data["rssi"][mask])),
        })

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("empty_csv", type=Path)
    parser.add_argument("motion_csv", type=Path)
    parser.add_argument("--out", type=Path, default=Path("csi_baseline_output"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    empty = load_and_filter(args.empty_csv, "E3_empty")
    motion = load_and_filter(args.motion_csv, "E4_motion")
    f_empty = make_window_features(empty)
    f_motion = make_window_features(motion)

    if f_empty.empty or f_motion.empty:
        raise RuntimeError("No usable windows. Check the packet filter and timestamps.")

    threshold = float(f_empty["normalized_cv_pct"].quantile(EMPTY_QUANTILE))
    f_empty["predicted_motion"] = f_empty["normalized_cv_pct"] > threshold
    f_motion["predicted_motion"] = f_motion["normalized_cv_pct"] > threshold

    false_alarm_fraction = float(f_empty["predicted_motion"].mean())
    motion_detection_fraction = float(f_motion["predicted_motion"].mean())

    # Optional descriptive AUC. Windows are correlated, so this is not
    # a statistically independent test-set performance estimate.
    try:
        from sklearn.metrics import roc_auc_score
        y = np.r_[np.zeros(len(f_empty)), np.ones(len(f_motion))]
        scores = np.r_[
            f_empty["normalized_cv_pct"].to_numpy(),
            f_motion["normalized_cv_pct"].to_numpy()
        ]
        auc = float(roc_auc_score(y, scores))
    except Exception:
        auc = float("nan")

    f_empty.assign(condition="empty").to_csv(
        args.out / "E3_window_features.csv", index=False
    )
    f_motion.assign(condition="motion").to_csv(
        args.out / "E4_window_features.csv", index=False
    )

    summary = pd.DataFrame([
        {
            "condition": "E3_empty",
            "raw_rows": empty["raw_rows"],
            "selected_HT_MCS3_rows": empty["selected_rows"],
            "windows": len(f_empty),
            "median_normalized_CV_pct": f_empty["normalized_cv_pct"].median(),
            "p95_normalized_CV_pct": f_empty["normalized_cv_pct"].quantile(.95),
            "median_temporal_difference": f_empty["temporal_difference"].median(),
            "median_RSSI_dBm": f_empty["mean_rssi_dbm"].median(),
        },
        {
            "condition": "E4_motion",
            "raw_rows": motion["raw_rows"],
            "selected_HT_MCS3_rows": motion["selected_rows"],
            "windows": len(f_motion),
            "median_normalized_CV_pct": f_motion["normalized_cv_pct"].median(),
            "p95_normalized_CV_pct": f_motion["normalized_cv_pct"].quantile(.95),
            "median_temporal_difference": f_motion["temporal_difference"].median(),
            "median_RSSI_dBm": f_motion["mean_rssi_dbm"].median(),
        },
    ])
    summary.to_csv(args.out / "summary.csv", index=False)

    plt.figure(figsize=(10, 4))
    plt.hist(
        f_empty["normalized_cv_pct"], bins=35, alpha=.65,
        label="E3 empty", density=True
    )
    plt.hist(
        f_motion["normalized_cv_pct"], bins=35, alpha=.65,
        label="E4 motion", density=True
    )
    plt.axvline(
        threshold, linestyle="--",
        label=f"E3 99th percentile threshold = {threshold:.2f}%"
    )
    plt.xlabel("1-second normalized CSI amplitude CV (%)")
    plt.ylabel("Density")
    plt.title("Empty-room versus motion feature distributions")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out / "feature_distribution.png", dpi=160)
    plt.close()

    print("\nAcquisition / detector baseline")
    print(summary.to_string(index=False))
    print(f"\nThreshold from E3 p99: {threshold:.4f}%")
    print(f"E3 windows above threshold (empirical false-alarm fraction): {false_alarm_fraction:.2%}")
    print(f"E4 windows above threshold (motion-window fraction): {motion_detection_fraction:.2%}")
    print(f"Descriptive window-level ROC-AUC: {auc:.4f}")
    print("\nImportant: these are exploratory, within-recording results, not validated deployment metrics.")
    print(f"Outputs saved to: {args.out.resolve()}")


if __name__ == "__main__":
    main()
