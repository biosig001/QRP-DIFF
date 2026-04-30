from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


_EPS = 1e-6
_DEFAULT_RLABEL_LEN = 15


def _z_score_inplace(signal: np.ndarray) -> np.ndarray:
    mean = signal.mean(axis=1, keepdims=True, dtype=np.float32)
    std = signal.std(axis=1, keepdims=True, dtype=np.float32)
    return (signal - mean) / (std + 1e-17)


def _min_max_scale_inplace(signal: np.ndarray) -> np.ndarray:
    min_val = signal.min(axis=1, keepdims=True)
    max_val = signal.max(axis=1, keepdims=True)
    return ((signal - min_val) / (max_val - min_val + _EPS)) * 2.0 - 1.0


def _normalize_pair(ppg_seg: np.ndarray, ecg_seg: np.ndarray, z_score_norm: bool, min_max_norm: bool):
    if z_score_norm:
        ppg_seg = _z_score_inplace(ppg_seg)
        ecg_seg = _z_score_inplace(ecg_seg)
    if min_max_norm:
        ppg_seg = _min_max_scale_inplace(ppg_seg)
        ecg_seg = _min_max_scale_inplace(ecg_seg)
    return ppg_seg, ecg_seg


def _build_rlabel_from_peaks(peaks: np.ndarray, length: int, rlabel_len: int) -> np.ndarray:
    labels = np.zeros(int(length), dtype=np.uint8)
    peaks = np.asarray(peaks, dtype=np.int64).reshape(-1)
    half = int(rlabel_len) // 2
    for peak in peaks:
        start = max(0, int(peak) - half)
        end = min(int(length), int(peak) + half + 1)
        labels[start:end] = 1
    return labels


def _adjust_rlabel_by_morphology(rlabel: np.ndarray, rlabel_len: int, default_rlabel_len: int) -> np.ndarray:
    source = (np.asarray(rlabel) > 0).astype(np.uint8).reshape(-1)
    target_half = int(rlabel_len) // 2
    source_half = int(default_rlabel_len) // 2
    delta = target_half - source_half
    if delta == 0:
        return source

    radius = abs(int(delta))
    kernel = np.ones(2 * radius + 1, dtype=np.uint8)
    conv = np.convolve(source, kernel, mode="same")
    if delta > 0:
        return (conv > 0).astype(np.uint8)
    return (conv >= kernel.size).astype(np.uint8)


def _resolve_rlabel(ecg_dict: dict, raw_rlabel: np.ndarray, rlabel_len: int) -> np.ndarray:
    raw_rlabel = (np.asarray(raw_rlabel) > 0).astype(np.uint8).reshape(-1)
    if int(rlabel_len) == _DEFAULT_RLABEL_LEN:
        return raw_rlabel
    peaks = ecg_dict.get("peaks")
    if peaks is not None:
        return _build_rlabel_from_peaks(peaks=peaks, length=raw_rlabel.shape[0], rlabel_len=rlabel_len)
    return _adjust_rlabel_by_morphology(
        rlabel=raw_rlabel,
        rlabel_len=rlabel_len,
        default_rlabel_len=_DEFAULT_RLABEL_LEN,
    )


class SegmentDataset(Dataset):
    def __init__(self, filepaths, config):
        self.filepaths = tuple(filepaths)
        self.config = config

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, index):
        data_dict = np.load(self.filepaths[index], allow_pickle=True).item()
        ppg_seg = np.asarray(data_dict["PPG"]["sig"], dtype=np.float32).reshape(1, -1)
        ecg_seg = np.asarray(data_dict["ECG"]["sig"], dtype=np.float32).reshape(1, -1)
        rlabel = _resolve_rlabel(
            ecg_dict=data_dict["ECG"],
            raw_rlabel=np.asarray(data_dict["ECG"]["rlabel"], dtype=np.uint8),
            rlabel_len=int(self.config.rlabel_len),
        )

        ppg_seg, ecg_seg = _normalize_pair(
            ppg_seg=ppg_seg,
            ecg_seg=ecg_seg,
            z_score_norm=bool(self.config.z_score_norm),
            min_max_norm=bool(self.config.min_max_norm),
        )

        return {
            "ppg": torch.from_numpy(np.ascontiguousarray(ppg_seg, dtype=np.float32)),
            "ecg": torch.from_numpy(np.ascontiguousarray(ecg_seg, dtype=np.float32)),
            "rlabel": torch.from_numpy(np.ascontiguousarray(rlabel)),
        }


def load_partition(path: str):
    partition = np.load(path, allow_pickle=True).item()
    trainset = tuple(partition["trainset"])
    valset = tuple(partition["valset"])
    return trainset, valset


def build_dataloader(filepaths, config, shuffle: bool, drop_last: bool):
    dataset = SegmentDataset(filepaths=filepaths, config=config)
    num_workers = max(int(config.num_workers), 0)
    loader_kwargs = {
        "batch_size": int(config.batch_size),
        "shuffle": bool(shuffle),
        "num_workers": num_workers,
        "drop_last": bool(drop_last),
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **loader_kwargs)
