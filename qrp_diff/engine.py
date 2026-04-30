from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from .metrics import evaluate_metrics
from .models.conditional_unet1d import ConditionalUnet1D
from .models.rpeak_unet import RPeakUNet
from .utils import (
    autocast_context,
    build_grad_scaler,
    build_noise_schedule,
    build_rpeak_loss,
    build_unet_down_dims,
    checkpoint_path,
    expand_rmask,
    init_weights,
    resolve_device,
    resolve_precision,
    rpeak_prob_from_logits,
    to_rlabel_mask,
    weighted_mse,
)


_EPS = 1e-12


class DiffusionSchedule:
    def __init__(self, noise_schedule, device):
        beta = torch.tensor(np.asarray(noise_schedule, dtype=np.float32), dtype=torch.float32, device=device)
        self.beta = beta
        self.alpha = 1.0 - beta
        self.alpha_cum = torch.cumprod(self.alpha, dim=0)

    @property
    def num_steps(self):
        return int(self.beta.shape[0])

    def q_sample(self, x0, t, noise):
        alpha_bar = self.alpha_cum[t].unsqueeze(1)
        return torch.sqrt(alpha_bar) * x0 + torch.sqrt(torch.clamp(1.0 - alpha_bar, min=0.0)) * noise

    def predict_x0(self, x_t, pred_noise, t):
        alpha_bar = self.alpha_cum[t].unsqueeze(1).clamp(min=_EPS)
        return (x_t - torch.sqrt(torch.clamp(1.0 - alpha_bar, min=0.0)) * pred_noise) / torch.sqrt(alpha_bar)


def _build_models(config, device):
    down_dims = build_unet_down_dims(
        base=config.denoiser_base_channels,
        multiplier=config.denoiser_channel_multiplier,
        levels=config.denoiser_num_levels,
        max_channels=config.denoiser_max_channels,
        n_groups=config.denoiser_groups,
    )
    denoiser = ConditionalUnet1D(
        input_dim=1,
        local_cond_dim=2,
        diffusion_step_embed_dim=config.denoiser_step_embed_dim,
        down_dims=down_dims,
        kernel_size=config.denoiser_kernel_size,
        n_groups=config.denoiser_groups,
    ).to(device)
    rpeak_predictor = RPeakUNet(
        input_channels=1,
        base_channels=config.rpeak_base_channels,
        kernel_size=config.rpeak_kernel_size,
    ).to(device)

    init_weights(denoiser, init_type="kaiming")
    init_weights(rpeak_predictor, init_type="kaiming")
    return denoiser, rpeak_predictor


def _prepare_batch(features, device):
    cond_signal = features["ppg"].to(device=device, dtype=torch.float32, non_blocking=True).squeeze(1)
    clean_signal = features["ecg"].to(device=device, dtype=torch.float32, non_blocking=True).squeeze(1)
    target_mask = to_rlabel_mask(features["rlabel"].to(device=device, dtype=torch.float32, non_blocking=True))
    return cond_signal, clean_signal, target_mask


def _build_rmask_weight(target_mask, config):
    if float(config.rmask_loss_weight) <= 0.0:
        return torch.ones_like(target_mask)
    expanded = expand_rmask(target_mask, radius=int(config.rmask_expand_radius))
    return 1.0 + float(config.rmask_loss_weight) * expanded


def _build_sampling_timesteps(total_steps: int, sample_steps: int, respacing: str, alpha_cum: np.ndarray):
    sample_steps = max(1, min(int(sample_steps), total_steps))
    if sample_steps == total_steps:
        return np.arange(total_steps, dtype=np.int64)

    if respacing == "uniform":
        timestep_float = np.linspace(0, total_steps - 1, sample_steps, dtype=np.float64)
    else:
        clipped = np.clip(alpha_cum, _EPS, 1.0 - _EPS)
        log_snr = np.log(clipped) - np.log1p(-clipped)
        target_log_snr = np.linspace(log_snr[0], log_snr[-1], sample_steps, dtype=np.float64)
        timestep_float = np.interp(
            target_log_snr,
            log_snr[::-1],
            np.arange(total_steps, dtype=np.float64)[::-1],
        )

    timestep_float[0] = 0.0
    timestep_float[-1] = float(total_steps - 1)
    timesteps = np.rint(timestep_float).astype(np.int64)
    min_allowed = 0
    for idx in range(sample_steps):
        remaining = sample_steps - idx - 1
        max_allowed = total_steps - 1 - remaining
        timesteps[idx] = min(max(timesteps[idx], min_allowed), max_allowed)
        min_allowed = timesteps[idx] + 1
    return timesteps


def _alpha_cum_to_beta(alpha_cum: np.ndarray):
    alpha_cum_prev = np.append(1.0, alpha_cum[:-1])
    beta = 1.0 - alpha_cum / np.maximum(alpha_cum_prev, _EPS)
    return np.clip(beta, 1e-8, 1.0 - 1e-8)


def _build_sampling_plan(config):
    train_beta = build_noise_schedule(config.diffusion_steps, config.noise_beta_start, config.noise_beta_end)
    train_alpha_cum = np.cumprod(1.0 - train_beta)
    infer_idx = _build_sampling_timesteps(
        total_steps=len(train_beta),
        sample_steps=config.sample_steps,
        respacing=config.sample_respacing,
        alpha_cum=train_alpha_cum,
    )
    infer_alpha_cum = train_alpha_cum[infer_idx]
    infer_beta = _alpha_cum_to_beta(infer_alpha_cum)
    return infer_beta, infer_alpha_cum, infer_idx.astype(np.float32)


def _sample_one(cond_signal, cond_rmask, denoiser, config):
    beta, alpha_cum, model_timesteps = _build_sampling_plan(config)
    x_t = torch.randn(cond_signal.shape[0], cond_signal.shape[-1], device=cond_signal.device)
    for step_idx in range(len(beta) - 1, -1, -1):
        alpha_bar_t = float(alpha_cum[step_idx])
        alpha_bar_prev = float(alpha_cum[step_idx - 1]) if step_idx > 0 else 1.0
        current_t = torch.full(
            (x_t.shape[0],),
            float(model_timesteps[step_idx]),
            device=x_t.device,
            dtype=x_t.dtype,
        )
        pred_noise = denoiser(x_t, cond_signal, current_t, rlabel=cond_rmask).squeeze(1)

        sqrt_alpha_bar_t = np.sqrt(max(alpha_bar_t, _EPS))
        sqrt_one_minus_alpha_bar_t = np.sqrt(max(1.0 - alpha_bar_t, 0.0))
        pred_x0 = (x_t - sqrt_one_minus_alpha_bar_t * pred_noise) / sqrt_alpha_bar_t
        if config.clip_denoised:
            pred_x0 = torch.clamp(
                pred_x0,
                min=-float(config.clip_denoised_range),
                max=float(config.clip_denoised_range),
            )

        if step_idx == 0:
            x_t = pred_x0
            continue

        sigma_sq = ((1.0 - alpha_bar_prev) / max(1.0 - alpha_bar_t, _EPS)) * float(beta[step_idx])
        sigma = float(np.sqrt(max(sigma_sq, 0.0)))
        direction_scale = np.sqrt(max(1.0 - alpha_bar_prev - sigma ** 2, 0.0))
        x_t = np.sqrt(max(alpha_bar_prev, 0.0)) * pred_x0 + direction_scale * pred_noise
        if sigma > 0.0:
            x_t = x_t + sigma * torch.randn_like(x_t)
    return x_t


def _load_checkpoint(config, device):
    ckpt = torch.load(checkpoint_path(config.model_dir, config.model_file), map_location=device)
    denoiser, rpeak_predictor = _build_models(config, device)
    denoiser.load_state_dict(ckpt["denoiser"])
    rpeak_predictor.load_state_dict(ckpt["rpeak_predictor"])
    denoiser.eval()
    rpeak_predictor.eval()
    return ckpt, denoiser, rpeak_predictor


def train(config, train_loader):
    device = resolve_device(config.device)
    precision = resolve_precision(config.precision, device.type)
    schedule = DiffusionSchedule(
        build_noise_schedule(config.diffusion_steps, config.noise_beta_start, config.noise_beta_end),
        device=device,
    )
    denoiser, rpeak_predictor = _build_models(config, device)

    optimizer = torch.optim.AdamW(
        list(denoiser.parameters()) + list(rpeak_predictor.parameters()),
        lr=float(config.lr),
        weight_decay=float(config.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(int(config.max_epoch), 1))
    scaler = build_grad_scaler(precision, device.type)
    diffusion_loss = nn.MSELoss(reduction="mean")

    best_loss = float("inf")
    for epoch in range(int(config.max_epoch)):
        denoiser.train()
        rpeak_predictor.train()

        epoch_loss_sum = 0.0
        epoch_steps = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.max_epoch}", dynamic_ncols=True, leave=False)
        for features in progress:
            optimizer.zero_grad(set_to_none=True)
            cond_signal, clean_signal, target_mask = _prepare_batch(features, device)
            t = torch.randint(0, schedule.num_steps, (clean_signal.shape[0],), device=device)
            noise = torch.randn_like(clean_signal)
            x_t = schedule.q_sample(clean_signal, t, noise)

            with autocast_context(precision, device.type):
                rpeak_logits = rpeak_predictor(cond_signal.unsqueeze(1))
                cond_rmask = rpeak_prob_from_logits(rpeak_logits)
                if bool(config.detach_rpeak_condition):
                    cond_rmask = cond_rmask.detach()
                pred_noise = denoiser(x_t, cond_signal, t, rlabel=cond_rmask).squeeze(1)
                pred_x0 = schedule.predict_x0(x_t, pred_noise, t)

                loss_diff = diffusion_loss(pred_noise, noise)
                loss_rpeak = build_rpeak_loss(rpeak_logits, target_mask)
                rmask_weight = _build_rmask_weight(target_mask, config)
                loss_x0 = weighted_mse(pred_x0, clean_signal, rmask_weight)

                loss = (
                    float(config.diffusion_loss_weight) * loss_diff
                    + float(config.x0_loss_weight) * loss_x0
                    + float(config.rpeak_loss_weight) * loss_rpeak
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if float(config.max_grad_norm) > 0.0:
                nn.utils.clip_grad_norm_(
                    list(denoiser.parameters()) + list(rpeak_predictor.parameters()),
                    float(config.max_grad_norm),
                )
            scaler.step(optimizer)
            scaler.update()

            epoch_steps += 1
            epoch_loss_sum += float(loss.item())
            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                diff=f"{loss_diff.item():.4f}",
                x0=f"{loss_x0.item():.4f}",
                r=f"{loss_rpeak.item():.4f}",
            )

        scheduler.step()
        epoch_loss = epoch_loss_sum / max(epoch_steps, 1)
        print(
            f"Epoch {epoch + 1}/{config.max_epoch} "
            f"loss={epoch_loss:.4f} lr={scheduler.get_last_lr()[0]:.6e}"
        )

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(
                {
                    "epoch": epoch + 1,
                    "config": asdict(config),
                    "denoiser": denoiser.state_dict(),
                    "rpeak_predictor": rpeak_predictor.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
                checkpoint_path(config.model_dir, config.model_file),
            )


def evaluate(config, dataloader):
    device = resolve_device(config.device)
    _, denoiser, rpeak_predictor = _load_checkpoint(config, device)

    refs = []
    preds = []
    with torch.no_grad():
        for features in tqdm(dataloader, desc="Evaluate", dynamic_ncols=True, leave=False):
            cond_signal, clean_signal, _ = _prepare_batch(features, device)
            rpeak_logits = rpeak_predictor(cond_signal.unsqueeze(1))
            cond_rmask = rpeak_prob_from_logits(rpeak_logits)

            pred_sum = None
            for _ in range(max(int(config.sample_k), 1)):
                pred = _sample_one(cond_signal, cond_rmask, denoiser, config)
                pred_sum = pred if pred_sum is None else pred_sum + pred
            pred_signal = pred_sum / float(max(int(config.sample_k), 1))

            refs.append(clean_signal.detach().cpu().numpy())
            preds.append(pred_signal.detach().cpu().numpy())

    refs = np.concatenate(refs, axis=0)
    preds = np.concatenate(preds, axis=0)
    return evaluate_metrics(refs=refs, preds=preds, fs=int(config.fs), align=bool(config.align_metrics))
