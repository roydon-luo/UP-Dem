# UP-Dem

Official code and pretrained model for **UP-Dem: Deep Unrolling Convolutional Sparse Coding for Color Polarization Image Demosaicking**, published in *IEEE Transactions on Image Processing* (2026). [Paper](https://doi.org/10.1109/TIP.2026.3730838) · [Open OPID dataset](https://huggingface.co/datasets/Roydon728/OPID).

UP-Dem reconstructs four RGB polarization views (0°, 45°, 90°, and 135°) from a color polarization filter array (CPFA) measurement. The model has a color reconstruction stage followed by a polarization reconstruction stage, with seven iterative CDU blocks plus the terminal block in each stage.

## Installation

Use Python 3.10 or newer. Install a [PyTorch and torchvision build](https://pytorch.org/get-started/locally/) suitable for your CPU or CUDA version, then:

```bash
pip install -r requirements.txt
```

The released checkpoint is [`checkpoints/updem.pth`](checkpoints/updem.pth).

## Quick start

The repository includes one real raw CPFA image and one four-angle OPID scene. From the repository root, run:

```bash
python infer.py --raw-root examples/raw --skip-rlp --output-dir outputs/quickstart --device cuda
python infer.py --rlp-root examples/paired --skip-raw --output-dir outputs/quickstart --device cuda
```

The reconstructed images are saved in `outputs/quickstart/Raw/album/` and `outputs/quickstart/RLP/OPID/OPID071/`. The paired example also produces `outputs/quickstart/RLP/metrics.csv`. Use `--device cpu` if CUDA is unavailable.

## Inference

For a folder of single-channel raw CPFA images (`.png`, `.jpg`, `.tif`, or `.tiff`):

```bash
python infer.py --raw-root /path/to/raw --skip-rlp --output-dir outputs/inference --device cuda
```

For paired full-resolution RGB polarization ground truth, organize scenes as below, then run the synthetic CPFA test:

```bash
python infer.py --rlp-root /path/to/paired --skip-raw --output-dir outputs/inference --device cuda
```

```text
paired/
  OPID/
    scene_001/
      0.png
      45.png
      90.png
      135.png
```

Use `--device cpu` when CUDA is unavailable. Results are written under `outputs/inference/Raw/` or `outputs/inference/RLP/`. Each scene includes the four reconstructed angle images, Stokes-derived visualizations, and a `.mat` file when SciPy is installed. Input images should use the same 4×4 CPFA arrangement and Bayer pattern as the paper; the default is RGGB with polarization offsets specified in `utils/initialization.py`. Verify the camera's pixel order before applying this checkpoint to another sensor.

Run both inputs together with `python infer.py --rlp-root /path/to/paired --raw-root /path/to/raw --output-dir outputs/inference --device cuda`. The RLP output includes `metrics.csv` with PSNR and SSIM against the four-angle input images.

## Training

Training data follows `dataset/scene/{0,45,90,135}.png`. Point `--train-root` to the parent directory containing the dataset folders, and repeat the option only when using multiple parent directories. Direct scene folders and the PIDSR naming convention `RGB_{0,45,90,135}.png` are also supported. Supply a separate validation set with `--val-root`; benchmark test scenes should not be used for validation. For example:

```bash
python train.py --train-root /path/to/trainsets --val-root /path/to/valsets --max-steps 100000 --output-dir outputs/train --device cuda
```

Defaults are 100,000 optimizer updates, batch size 24, 128?128 paired random crops, Adam at 1e-4, and seven iterative CDU blocks. Training budgets are specified in updates rather than epochs so that the number of updates does not depend on the dataset size. The learning rate is multiplied by 0.1 after steps 50,000 and 75,000. The staged loss uses reconstruction MSE for the first 50 updates, adds polarization loss through step 155, and uses self-similarity plus polarization losses afterward. These loss-stage boundaries retain the previous PIDSR108/batch24 update counts and can be changed with `--mse-steps` and `--polar-steps`.

Source images retain their original resolution and 8-bit or 16-bit precision before cropping, with normalization by 255 or 65535, respectively. Each training sample uses one uniformly random spatial crop shared by all four angles; flips and rotations are disabled by default. Validation uses a fixed 128?128 center crop per scene, aligned to the 4?4 CPFA pattern. Validation and checkpoint saving run every 100 updates (`--eval-every`) and at the final step. Full-resolution test evaluation remains separate from this validation signal.

The latest training checkpoint is saved as `latest.pth`, and the checkpoint with the highest validation crop CPSNR is saved as `best.pth`. Resume training with:

```bash
python train.py --train-root /path/to/trainsets --val-root /path/to/valsets --max-steps 100000 --output-dir outputs/train --device cuda --resume outputs/train/latest.pth
```

`--max-steps` is the total update budget, including updates before resuming. Model, optimizer, learning rate, step counters, and Python/Torch random states are restored; the shuffled data pass restarts rather than restoring its exact sampler position. Configuration, split manifests, and training history are saved alongside the checkpoints. A quick integration run using separate training and validation scenes is:

```bash
python train.py --train-root /path/to/trainsets --val-root /path/to/valsets --batch-size 1 --max-steps 1 --output-dir outputs/smoke --device cuda
```

The default runs the full fixed-step budget. Optional `--early-stop` instead uses validation plateaus to adjust the learning rate and stop training; see `python train.py --help`. The previous epoch-based trainer is retained as `train_legacy.py` for controlled comparisons.

Training from scratch depends on the dataset and augmentation used. The command above does not recreate the exact training set or experimental environment used for the released checkpoint. The 100,000-update budget is a training default, not a guarantee of convergence, and has not yet been validated by a completed full-length run. The available training code uses a noise scale of 0.04, whereas the paper reports 0.1; this discrepancy is being checked against the original experiment settings.

## Data

OPID is our outdoor polarization image dataset with 80 distinct scenes at 1024×1024 resolution. A division-of-time system with a rotating polarizer captures RGB images at 0°, 45°, 90°, and 135° for each scene. The scenes include vehicles, electric scooters, buildings, and wider city views at different distances and under morning, noon, and evening illumination. For each angle, 50 frames are averaged to reduce sensor noise while keeping the four-angle acquisition of a scene to approximately one minute. These four-angle images provide reference data for synthetic CPFA evaluation and can be arranged in the paired layout shown above.

The full OPID dataset is openly available at [Roydon728/OPID on Hugging Face](https://huggingface.co/datasets/Roydon728/OPID). This code repository includes one paired OPID example scene, while the complete dataset is hosted separately. The dataset loader supports the formats described above; public MQ and PIDSR datasets are third-party resources governed by their own terms.

## Citation

```bibtex
@article{luo2026updem,
  title   = {UP-Dem: Deep Unrolling Convolutional Sparse Coding for Color Polarization Image Demosaicking},
  author  = {Luo, Yidong and Wu, Caiyun and Li, Chenggong and Wang, Ping and Yuan, Xin and Yang, Kailun and Zhang, Junchao},
  journal = {IEEE Transactions on Image Processing},
  year    = {2026},
  volume  = {35},
  number  = {},
  pages   = {10152-10166},
  doi     = {10.1109/TIP.2026.3730838}
}
```

## License and acknowledgments

The project code is released under the [MIT License](LICENSE). The SFI components in `utils/SFI.py` were adapted from [Restormer](https://github.com/swz30/Restormer), and the SSIM implementation in `utils/losses.py` was adapted from [pytorch-ssim](https://github.com/Po-Hsun-Su/pytorch-ssim). See [third-party notices](THIRD_PARTY_NOTICES.md).
