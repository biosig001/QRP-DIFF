import numpy as np
import neurokit2 as nk
from scipy.signal import correlate


_EPS = 1e-12


def _to_2d_samples(x):
    x = np.asarray(x, dtype=np.float64)
    x = np.nan_to_num(x)
    if x.ndim == 1:
        return x[None, :]
    if x.ndim == 2:
        return x
    return x.reshape(x.shape[0], -1)


def calculate_rmse(gt, fake):
    real = np.ravel(_to_2d_samples(gt))
    pred = np.ravel(_to_2d_samples(fake))
    n = min(real.size, pred.size)
    return float(np.sqrt(np.mean((real[:n] - pred[:n]) ** 2)))


def calculate_psnr(gt, fake):
    real = np.ravel(_to_2d_samples(gt))
    pred = np.ravel(_to_2d_samples(fake))
    n = min(real.size, pred.size)
    mse = np.mean((real[:n] - pred[:n]) ** 2)
    if mse <= _EPS:
        return float("inf")
    peak = np.max(np.abs(real[:n]))
    if peak <= _EPS:
        peak = 1.0
    return float(10.0 * np.log10((peak ** 2) / (mse + _EPS)))


def calculate_ssim(gt, fake):
    real = _to_2d_samples(gt)
    pred = _to_2d_samples(fake)
    n = min(real.shape[0], pred.shape[0])
    length = min(real.shape[1], pred.shape[1])
    scores = []
    for idx in range(n):
        x = real[idx, :length]
        y = pred[idx, :length]
        mu_x = np.mean(x)
        mu_y = np.mean(y)
        var_x = np.mean((x - mu_x) ** 2)
        var_y = np.mean((y - mu_y) ** 2)
        cov_xy = np.mean((x - mu_x) * (y - mu_y))
        data_range = max(np.max(x), np.max(y)) - min(np.min(x), np.min(y))
        if data_range <= _EPS:
            data_range = 1.0
        c1 = (0.01 * data_range) ** 2
        c2 = (0.03 * data_range) ** 2
        num = (2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)
        den = (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)
        scores.append(num / (den + _EPS))
    return float(np.mean(scores))


def _dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    prev = np.full(b.shape[0] + 1, np.inf, dtype=np.float64)
    curr = np.full(b.shape[0] + 1, np.inf, dtype=np.float64)
    prev[0] = 0.0
    for i in range(1, a.shape[0] + 1):
        curr[0] = np.inf
        for j in range(1, b.shape[0] + 1):
            cost = abs(a[i - 1] - b[j - 1])
            curr[j] = cost + min(curr[j - 1], prev[j], prev[j - 1])
        prev, curr = curr, prev
    return float(prev[-1])


def _align_ecg_signals(ref: np.ndarray, pred: np.ndarray, max_delay_ms: int, fs: int):
    max_delay_samples = int((max_delay_ms / 1000.0) * fs)
    corr = correlate(ref, pred, mode="full")
    lags = np.arange(-len(pred) + 1, len(ref))
    valid = np.where(np.abs(lags) <= max_delay_samples)[0]
    corr = corr[valid]
    lags = lags[valid]
    lag = int(lags[np.argmax(corr)])
    if lag < 0:
        return ref[: len(ref) + lag], pred[-lag:]
    return ref[lag:], pred[: len(pred) - lag]


def evaluate_metrics(refs, preds, fs: int, align: bool = True, max_delay_ms: int = 100):
    refs = _to_2d_samples(refs)
    preds = _to_2d_samples(preds)

    dtw_scores = []
    for idx in range(min(refs.shape[0], preds.shape[0])):
        ref = nk.ecg_clean(np.nan_to_num(refs[idx]), sampling_rate=fs, method="pantompkins1985")
        pred = nk.ecg_clean(np.nan_to_num(preds[idx]), sampling_rate=fs, method="pantompkins1985")
        if align:
            ref, pred = _align_ecg_signals(ref, pred, max_delay_ms=max_delay_ms, fs=fs)
        dtw_scores.append(_dtw_distance(ref, pred))

    return {
        "RMSE": calculate_rmse(refs, preds),
        "DTW": float(np.mean(dtw_scores)),
        "SSIM": calculate_ssim(refs, preds),
        "PSNR": calculate_psnr(refs, preds),
    }
