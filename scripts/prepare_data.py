import argparse
import pickle
from pathlib import Path

import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.interpolate import splrep, splev
from scipy.signal import find_peaks
from tqdm import tqdm


TARGET_FS = 128
SEG_SECONDS = 4
SEG_LEN = TARGET_FS * SEG_SECONDS


def load_pickle(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


def filter_signals(ppg, ecg, ppg_fs, ecg_fs=None):
    if ecg_fs is None:
        ecg_fs = ppg_fs
    ppg = nk.ppg_clean(np.nan_to_num(ppg), sampling_rate=ppg_fs)
    ecg = nk.ecg_clean(np.nan_to_num(ecg), sampling_rate=ecg_fs, method="pantompkins1985")
    return np.asarray(ppg), np.asarray(ecg)


def resample_signal(signal, origin_fs, target_fs):
    signal = np.asarray(signal, dtype=np.float64).reshape(-1)
    target_len = int(round(len(signal) * float(target_fs) / float(origin_fs)))
    x_old = np.arange(len(signal))
    x_new = np.linspace(0, len(signal) - 1, target_len, dtype=np.float64)
    tck = splrep(x_old, signal, k=min(3, len(signal) - 1))
    return np.asarray(splev(x_new, tck), dtype=np.float32)


def detect_r_peaks(ecg_signal, fs):
    ecg_diff = np.diff(ecg_signal)
    ecg_squared = ecg_diff ** 2
    window_size = max(int(0.150 * fs), 1)
    integrated = np.convolve(ecg_squared, np.ones(window_size) / window_size, mode="same")
    threshold = float(np.mean(integrated))
    peaks, _ = find_peaks(integrated, height=threshold, distance=max(int(0.3 * fs), 1))
    return peaks


def build_peak_mask(peaks, length, width=15):
    labels = np.zeros(int(length), dtype=np.uint8)
    half = int(width) // 2
    for peak in np.asarray(peaks, dtype=np.int64):
        start = max(0, int(peak) - half)
        end = min(int(length), int(peak) + half + 1)
        labels[start:end] = 1
    return labels


def crop_and_save(ppg, ecg, peaks, dataset_name, subject_name, output_dir: Path, ppg_scale=1.0, ecg_scale=1.0):
    peak_mask = build_peak_mask(peaks, len(ecg), width=15)
    saved = 0
    for idx in range(len(ppg) // SEG_LEN):
        start = idx * SEG_LEN
        end = (idx + 1) * SEG_LEN
        crop_ppg = ppg[start:end].copy() / float(ppg_scale)
        crop_ecg = ecg[start:end].copy() / float(ecg_scale)
        crop_rlabel = peak_mask[start:end].copy()
        crop_peaks = peaks[(peaks >= start) & (peaks < end)] - start

        if np.isnan(crop_ppg).any() or np.isnan(crop_ecg).any():
            continue

        data_dict = {
            "PPG": {
                "sig_fs": TARGET_FS,
                "sig_len": len(crop_ppg),
                "sig": crop_ppg,
            },
            "ECG": {
                "sig_fs": TARGET_FS,
                "sig_len": len(crop_ecg),
                "sig": crop_ecg,
                "rlabel": crop_rlabel,
                "peaks": crop_peaks,
            },
        }
        filename = f"{subject_name}_{str(idx + 1).zfill(6 if dataset_name != 'WESAD' else 7)}.npy"
        np.save(output_dir / filename, data_dict)
        saved += 1
    return saved


def process_bidmc(raw_root: Path, output_root: Path):
    dataset_root = raw_root / "BIDMC"
    paths = sorted((dataset_root / "bidmc_csv").glob("*_*_Signals.csv"))
    save_dir = output_root / "Formatting" / "BIDMC"
    save_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for path in tqdm(paths, desc="BIDMC"):
        data = pd.read_csv(path)
        ppg, ecg = filter_signals(data[" PLETH"].values, data[" II"].values, ppg_fs=125)
        ppg = resample_signal(ppg, 125, TARGET_FS)
        ecg = resample_signal(ecg, 125, TARGET_FS)
        peaks = detect_r_peaks(ecg, TARGET_FS)
        saved += crop_and_save(ppg, ecg, peaks, "BIDMC", path.stem, save_dir)
    print(f"[BIDMC] saved {saved} segments.")


def process_capnobase(raw_root: Path, output_root: Path):
    dataset_root = raw_root / "CapnoBase"
    paths = sorted((dataset_root / "data" / "csv").glob("*_8min_signal.csv"))
    save_dir = output_root / "Formatting" / "CapnoBase"
    save_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for path in tqdm(paths, desc="CapnoBase"):
        data = pd.read_csv(path)
        ppg, ecg = filter_signals(data["pleth_y"].values, data["ecg_y"].values, ppg_fs=300)
        ppg = resample_signal(ppg, 300, TARGET_FS)
        ecg = resample_signal(ecg, 300, TARGET_FS)
        peaks = detect_r_peaks(ecg, TARGET_FS)
        saved += crop_and_save(ppg, ecg, peaks, "CapnoBase", path.stem, save_dir, ppg_scale=10.0, ecg_scale=10.0)
    print(f"[CapnoBase] saved {saved} segments.")


def process_wesad(raw_root: Path, output_root: Path):
    dataset_root = raw_root / "WESAD"
    paths = sorted(dataset_root.glob("S*/*.pkl"))
    save_dir = output_root / "Formatting" / "WESAD"
    save_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for path in tqdm(paths, desc="WESAD"):
        data = load_pickle(path)
        ppg = data["signal"]["wrist"]["BVP"].copy()
        ecg = data["signal"]["chest"]["ECG"].copy()
        ppg, ecg = filter_signals(ppg, ecg, ppg_fs=64, ecg_fs=700)
        ppg = resample_signal(ppg, 64, TARGET_FS)
        ecg = resample_signal(ecg, 700, TARGET_FS)
        peaks = detect_r_peaks(ecg, TARGET_FS)
        saved += crop_and_save(ppg, ecg, peaks, "WESAD", path.stem, save_dir, ppg_scale=100.0)
    print(f"[WESAD] saved {saved} segments.")


def main():
    parser = argparse.ArgumentParser(description="Prepare formatted 4-second PPG/ECG segments for QRP-DIFF.")
    parser.add_argument(
        "--dataset",
        default="all",
        choices=["all", "bidmc", "capnobase", "wesad"],
    )
    parser.add_argument("--raw-root", required=True, help="Root that contains BIDMC/ CapnoBase/ WESAD/.")
    parser.add_argument("--output-root", required=True, help="Root where Formatting/ and partition/ will be created.")
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    output_root = Path(args.output_root)

    if args.dataset in {"all", "bidmc"}:
        process_bidmc(raw_root, output_root)
    if args.dataset in {"all", "capnobase"}:
        process_capnobase(raw_root, output_root)
    if args.dataset in {"all", "wesad"}:
        process_wesad(raw_root, output_root)


if __name__ == "__main__":
    main()
