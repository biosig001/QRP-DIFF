# QRP-DIFF

Official PyTorch implementation of **QRP-DIFF: Quasi-periodic R-Mask Prior-Guided Conditional Diffusion for PPG-to-ECG Reconstruction**.






## Training And Evaluation



Train and then evaluate on BIDMC:

```bash
python main.py \
  --train \
  --db BIDMC \
  --partition-path /path/to/PPG2ECG/partition/BIDMC_Partition_same_record.npy \
  --model-dir checkpoints
```

Evaluate an existing checkpoint:

```bash
python main.py \
  --db BIDMC \
  --partition-path /path/to/PPG2ECG/partition/BIDMC_Partition_same_record.npy \
  --model-dir checkpoints
```

## Main Arguments

- `--diffusion-steps`: total forward diffusion steps
- `--sample-steps`: reverse sampling steps used at inference
- `--sample-k`: number of independent reconstructions averaged at inference
- `--x0-loss-weight`: weight of the clean-signal reconstruction loss
- `--rpeak-loss-weight`: weight of the predicted R-Mask supervision loss
- `--rlabel-len`: R-Mask length used by the dataloader


## Output

Checkpoints are saved to:

```text
<model-dir>/<model-file>.pt
```

Evaluation prints and optionally saves the four metrics used in the paper:

- `RMSE`
- `DTW`
- `SSIM`
- `PSNR`

## Acknowledgment

This open-source release also refers to the public project
[`cjw94103/PPG2ECG_based_Application_Research`](https://github.com/cjw94103/PPG2ECG_based_Application_Research).

