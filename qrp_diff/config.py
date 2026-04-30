from dataclasses import dataclass


@dataclass
class QRPDiffConfig:
    db: str = "BIDMC"
    partition_path: str = ""
    model_dir: str = "checkpoints"
    model_file: str = "qrp_diff_BIDMC"

    batch_size: int = 64
    num_workers: int = 4
    fs: int = 128
    seg_len: int = 512
    rlabel_len: int = 15
    min_max_norm: bool = True
    z_score_norm: bool = True

    diffusion_steps: int = 50
    sample_steps: int = 10
    sample_k: int = 5
    sample_respacing: str = "uniform"
    noise_beta_start: float = 1e-3
    noise_beta_end: float = 1e-1

    lr: float = 1e-4
    weight_decay: float = 0.0
    max_epoch: int = 300
    precision: str = "fp32"
    max_grad_norm: float = 1.0

    diffusion_loss_weight: float = 1.0
    x0_loss_weight: float = 1.0
    rpeak_loss_weight: float = 0.1
    rmask_loss_weight: float = 0.0
    rmask_expand_radius: int = 0
    detach_rpeak_condition: bool = True

    clip_denoised: bool = True
    clip_denoised_range: float = 1.0
    align_metrics: bool = True

    denoiser_base_channels: int = 32
    denoiser_channel_multiplier: int = 2
    denoiser_num_levels: int = 3
    denoiser_max_channels: int = 128
    denoiser_step_embed_dim: int = 128
    denoiser_kernel_size: int = 9
    denoiser_groups: int = 8

    rpeak_base_channels: int = 32
    rpeak_kernel_size: int = 9

    device: str = "cuda"
    seed: int = 1
