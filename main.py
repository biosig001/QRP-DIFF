import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from qrp_diff.config import QRPDiffConfig
from qrp_diff.data import build_dataloader, load_partition
from qrp_diff.engine import evaluate, train
from qrp_diff.utils import set_seed


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"1", "true", "t", "yes", "y"}:
        return True
    if value in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid bool value: {value}")


def build_parser():
    parser = argparse.ArgumentParser(description="QRP-DIFF: PPG-to-ECG reconstruction.")
    parser.add_argument("--train", action="store_true", help="Train before evaluation.")
    parser.add_argument("--db", default="BIDMC", help="Dataset name, used for checkpoint naming only.")
    parser.add_argument("--partition-path", required=True, help="Path to a saved train/val partition .npy file.")
    parser.add_argument("--model-dir", default="checkpoints", help="Directory for checkpoint files.")
    parser.add_argument("--model-file", default="", help="Checkpoint stem. Default: qrp_diff_<db>")
    parser.add_argument("--metrics-path", default="", help="Optional path to save metrics JSON.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--fs", type=int, default=128)
    parser.add_argument("--seg-len", type=int, default=512)
    parser.add_argument("--rlabel-len", type=int, default=15)
    parser.add_argument("--min-max-norm", type=str2bool, default=True)
    parser.add_argument("--z-score-norm", type=str2bool, default=True)

    parser.add_argument("--diffusion-steps", type=int, default=50)
    parser.add_argument("--sample-steps", type=int, default=10)
    parser.add_argument("--sample-k", type=int, default=5)
    parser.add_argument("--sample-respacing", choices=["uniform", "logsnr"], default="uniform")
    parser.add_argument("--noise-beta-start", type=float, default=1e-3)
    parser.add_argument("--noise-beta-end", type=float, default=1e-1)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-epoch", type=int, default=300)
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)

    parser.add_argument("--diffusion-loss-weight", type=float, default=1.0)
    parser.add_argument("--x0-loss-weight", type=float, default=1.0)
    parser.add_argument("--rpeak-loss-weight", type=float, default=0.1)
    parser.add_argument("--rmask-loss-weight", type=float, default=0.0)
    parser.add_argument("--rmask-expand-radius", type=int, default=0)
    parser.add_argument("--detach-rpeak-condition", type=str2bool, default=True)
    parser.add_argument("--clip-denoised", type=str2bool, default=True)
    parser.add_argument("--clip-denoised-range", type=float, default=1.0)
    parser.add_argument("--align-metrics", type=str2bool, default=True)

    parser.add_argument("--denoiser-base-channels", type=int, default=32)
    parser.add_argument("--denoiser-channel-multiplier", type=int, default=2)
    parser.add_argument("--denoiser-num-levels", type=int, default=3)
    parser.add_argument("--denoiser-max-channels", type=int, default=128)
    parser.add_argument("--denoiser-step-embed-dim", type=int, default=128)
    parser.add_argument("--denoiser-kernel-size", type=int, default=9)
    parser.add_argument("--denoiser-groups", type=int, default=8)

    parser.add_argument("--rpeak-base-channels", type=int, default=32)
    parser.add_argument("--rpeak-kernel-size", type=int, default=9)
    return parser


def build_config(args) -> QRPDiffConfig:
    model_file = args.model_file.strip() or f"qrp_diff_{args.db}"
    return QRPDiffConfig(
        db=args.db,
        partition_path=args.partition_path,
        model_dir=args.model_dir,
        model_file=model_file,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        fs=args.fs,
        seg_len=args.seg_len,
        rlabel_len=args.rlabel_len,
        min_max_norm=args.min_max_norm,
        z_score_norm=args.z_score_norm,
        diffusion_steps=args.diffusion_steps,
        sample_steps=args.sample_steps,
        sample_k=args.sample_k,
        sample_respacing=args.sample_respacing,
        noise_beta_start=args.noise_beta_start,
        noise_beta_end=args.noise_beta_end,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_epoch=args.max_epoch,
        precision=args.precision,
        max_grad_norm=args.max_grad_norm,
        diffusion_loss_weight=args.diffusion_loss_weight,
        x0_loss_weight=args.x0_loss_weight,
        rpeak_loss_weight=args.rpeak_loss_weight,
        rmask_loss_weight=args.rmask_loss_weight,
        rmask_expand_radius=args.rmask_expand_radius,
        detach_rpeak_condition=args.detach_rpeak_condition,
        clip_denoised=args.clip_denoised,
        clip_denoised_range=args.clip_denoised_range,
        align_metrics=args.align_metrics,
        denoiser_base_channels=args.denoiser_base_channels,
        denoiser_channel_multiplier=args.denoiser_channel_multiplier,
        denoiser_num_levels=args.denoiser_num_levels,
        denoiser_max_channels=args.denoiser_max_channels,
        denoiser_step_embed_dim=args.denoiser_step_embed_dim,
        denoiser_kernel_size=args.denoiser_kernel_size,
        denoiser_groups=args.denoiser_groups,
        rpeak_base_channels=args.rpeak_base_channels,
        rpeak_kernel_size=args.rpeak_kernel_size,
        device=args.device,
        seed=args.seed,
    )


def main():
    args = build_parser().parse_args()
    config = build_config(args)
    set_seed(config.seed)

    train_paths, val_paths = load_partition(config.partition_path)
    train_loader = build_dataloader(
        filepaths=train_paths,
        config=config,
        shuffle=True,
        drop_last=True,
    )
    val_loader = build_dataloader(
        filepaths=val_paths,
        config=config,
        shuffle=False,
        drop_last=False,
    )

    if args.train:
        train(config=config, train_loader=train_loader)

    metrics = evaluate(config=config, dataloader=val_loader)
    payload = {
        "metrics": metrics,
        "config": asdict(config),
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))

    if args.metrics_path:
        metrics_path = Path(args.metrics_path)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
