# ResNet-50 stochastic depth on CIFAR-10

Run in Bash from the server repository root, with the project environment
in `.venv` and a free CUDA device. The launcher extracts the requested revision
to a new directory without changing the current checkout.

```bash
git fetch origin feature/resnet50-sd150-sampled5 &&
rev=$(git rev-parse FETCH_HEAD) &&
git show "${rev}:scripts/launch_sd150.sh" | bash -s -- "$rev"
```

Append `--inspect` after the revision to build and check all five parameter
profiles on CPU without loading CIFAR-10 or fitting a network. In training
mode the launcher uses eight CPU threads and two loader workers, prints the
PID and log, and follows the log. Ctrl+C only leaves the log viewer.
The data loader can download CIFAR-10 into the server's data directory.

## Protocol

- Each of 0.9, 0.8, 0.7, 0.5 and 0.3 is the final survival probability
  in a linear schedule over 16 residual branches. Initialize a fresh CIFAR
  ResNet-50 per point with seed 42. Each fit uses 150 epochs of SGD,
  learning rate 0.1 with cosine decay over 150 epochs, momentum 0.9,
  weight decay 0.0005, no Nesterov and no label smoothing.
- Split 45,000 training and 5,000 validation images with seed 42. Use
  batch size 128, dropping the incomplete training batch only. Select the
  earliest maximum of full-network validation accuracy. Validation applies
  the survival multipliers to all residual branches.
- For each frozen best checkpoint, make five independent passes over the
  official 10,000-image test set (seeds 42 through 46). Each branch draws
  a single Bernoulli decision shared by the batch. Skip closed branches
  and execute open branches without rescaling. Always execute shortcuts.
  Verify that weights and BatchNorm buffers remain unchanged. Accuracy is
  total correct divided by total images, including the final 16. Report the
  mean and sample standard deviation over masks for one trained model.
- The model retains all 23,547,338 parameters. Expected active parameters
  use survival probabilities. Observed active counts use measured mask
  frequencies weighted by batch size. These describe conditional execution.

## Results and interruption

`outputs/runs/resnet50_sd150_<first 12 SHA characters>/summary.csv`
is updated after each model. Each probability has a directory containing
training history, best and latest checkpoints, five JSON test reports
and a per-repeat CSV. The test spread is in percentage points.
The results directory is locked during execution. Relaunch the same revision
after an interruption to resume from the last saved epoch, with optimizer,
cosine scheduler and PyTorch RNG states. Completed runs and valid test passes
are reused. Keep the same environment and directory. No prior 200-epoch
checkpoints are used.
