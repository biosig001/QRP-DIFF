import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.nn import init


_EPS = 1e-6


def set_seed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


def build_noise_schedule(steps: int, beta_start: float, beta_end: float) -> np.ndarray:
    steps = max(int(steps), 1)
    ramp = np.linspace(0.0, 1.0, steps, dtype=np.float64)
    schedule = float(beta_start) + (float(beta_end) - float(beta_start)) * ramp
    if np.any(schedule <= 0.0) or np.any(schedule >= 1.0):
        raise ValueError("Noise schedule values must be in (0, 1).")
    return schedule.astype(np.float32)


def resolve_device(device) -> torch.device:
    parsed = torch.device(device)
    if parsed.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return parsed


def resolve_precision(precision: str, device_type: str) -> str:
    precision = str(precision or "fp32").strip().lower()
    aliases = {
        "float32": "fp32",
        "float16": "fp16",
        "bfloat16": "bf16",
    }
    precision = aliases.get(precision, precision)
    if precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError(f"Unsupported precision: {precision}")
    if device_type != "cuda" and precision != "fp32":
        return "fp32"
    return precision


def autocast_context(precision: str, device_type: str):
    if device_type != "cuda" or precision == "fp32":
        return nullcontext()
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.cuda.amp.autocast(enabled=True, dtype=dtype)


def build_grad_scaler(precision: str, device_type: str):
    return torch.cuda.amp.GradScaler(enabled=(device_type == "cuda" and precision == "fp16"))


def init_weights(net, init_type="kaiming", init_gain=None):
    if init_type is None:
        return net
    init_type = str(init_type).strip().lower()
    if init_gain is None:
        init_gain = 0.02 if init_type == "normal" else 1.0

    def init_func(module):
        classname = module.__class__.__name__
        has_weight = hasattr(module, "weight")
        is_affine = classname.find("Conv") != -1 or classname.find("Linear") != -1
        if has_weight and is_affine:
            if init_type == "normal":
                init.normal_(module.weight.data, 0.0, init_gain)
            elif init_type == "xavier":
                init.xavier_normal_(module.weight.data, gain=init_gain)
            elif init_type == "kaiming":
                init.kaiming_normal_(module.weight.data, a=0, mode="fan_in")
            elif init_type == "orthogonal":
                init.orthogonal_(module.weight.data, gain=init_gain)
            else:
                raise NotImplementedError(f"Unsupported init type: {init_type}")
            if hasattr(module, "bias") and module.bias is not None:
                init.constant_(module.bias.data, 0.0)
        elif classname.find("BatchNorm1d") != -1:
            init.normal_(module.weight.data, 1.0, init_gain)
            init.constant_(module.bias.data, 0.0)

    net.apply(init_func)
    return net


def normalize_noise(noise: torch.Tensor) -> torch.Tensor:
    flat = noise.view(noise.shape[0], -1)
    min_v = flat.min(dim=1, keepdim=True).values
    max_v = flat.max(dim=1, keepdim=True).values
    scaled = (flat - min_v) / (max_v - min_v).clamp_min(_EPS)
    return (2.0 * scaled - 1.0).view_as(noise)


def to_rlabel_mask(rlabel: torch.Tensor) -> torch.Tensor:
    if rlabel.ndim == 3:
        rlabel = rlabel[:, 0, :]
    return (rlabel > 0.5).float()


def expand_rmask(mask: torch.Tensor, radius: int) -> torch.Tensor:
    radius = int(radius)
    if radius <= 0:
        return mask
    kernel = 2 * radius + 1
    expanded = torch.nn.functional.max_pool1d(mask.unsqueeze(1), kernel_size=kernel, stride=1, padding=radius)
    return expanded.squeeze(1)


def weighted_mse(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    norm_weight = weight / weight.mean(dim=1, keepdim=True).clamp_min(_EPS)
    return ((pred - target) ** 2 * norm_weight).mean()


def rpeak_prob_from_logits(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 3 or logits.shape[1] != 1:
        raise ValueError(f"R-peak logits must be [B,1,T], got shape={tuple(logits.shape)}")
    return torch.sigmoid(logits[:, 0, :])


def build_rpeak_loss(logits: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
    if logits.shape[-1] != target_mask.shape[-1]:
        raise ValueError("R-peak prediction length mismatch.")
    return nn.functional.binary_cross_entropy_with_logits(logits[:, 0, :], target_mask)


def build_unet_down_dims(base: int, multiplier: int, levels: int, max_channels: int, n_groups: int):
    dims = []
    channels = max(int(base), 8)
    for _ in range(max(int(levels), 2)):
        current = min(channels, int(max_channels))
        if current % int(n_groups) != 0:
            current = current + (int(n_groups) - current % int(n_groups))
        dims.append(current)
        channels *= max(int(multiplier), 1)
    return dims


def checkpoint_path(model_dir: str, model_file: str) -> Path:
    path = Path(model_dir)
    path.mkdir(parents=True, exist_ok=True)
    filename = model_file if model_file.endswith(".pt") else f"{model_file}.pt"
    return path / filename
