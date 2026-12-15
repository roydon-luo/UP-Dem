# Step-based training update

- Public train.py now uses 100000 optimizer updates, batch size 24, Adam 1e-4.
- Fixed LR drops by 0.1 after steps 50000 and 75000; loss stages at 50/155 steps.
- Independent validation required, evaluation/checkpoint interval 100 steps.
- uint16 RGB PNG loading retains original precision (normalization by 65535).
- Direct scene folders and RGB_angle.png naming are supported.
- Best/latest checkpoints, optimizer/control/random-state restoration, split manifests.
- Resume restarts the shuffled data pass; sampler cursor is not restored exactly.
- Optional validation-plateau early stopping; legacy epoch trainer retained.
- Fixed-step completion does not assert convergence. The 100000-step default has
  not yet completed a full validation run and is not claimed to reproduce paper results.
- Published pretrained checkpoint is unchanged; no new retraining weights included.

Dependencies: install CUDA-compatible torch/torchvision separately, then requirements.txt.
See README for dataset layout, validation separation and training commands.
