# CV Bootcamp: Learning with Noisy Labels

This repository contains my partial submission for a computer vision bootcamp on learning from noisy image labels. I used the supplied ResNet-18 architecture and CIFAR-10N worst-label split to profile annotation noise, train reference models, and explore early stopping.

## What was completed

- **Noise profiling:** 18,109 of 45,000 training labels differ from the clean labels, a measured noise rate of **40.24%**. The most frequent confusions include truck ↔ automobile and cat ↔ dog. See [the noise profile](analysis/noise_profile_summary.txt) and [confusion matrix](analysis/confusion_matrix.csv).
- **Task 1:** Trained clean-reference and noisy-label cross-entropy models and saved their predictions.
- **Task 2:** Trained an early-stopping experiment. The available noisy-validation checkpoint peaked at **epoch 42** with **55.46%** validation accuracy.

## Scope and limitations

This is **not a complete solution** to all bootcamp tasks. Per-epoch training dynamics were not preserved, so the onset of memorization cannot be established from the saved artifacts. Task 3 noise-score comparisons, Task 4 robust-training experiments, and Task 5 synthetic-noise comparison were not completed. The corresponding fields in [results.json](results.json) are intentionally empty. See [report.md](report.md) for the task-by-task status.

The supplied dataset and model checkpoints are not included in this repository.

## Repository contents

| Path | Purpose |
| --- | --- |
| [code/](code/) | Data utilities, noise profiling, and training scripts |
| [model.py](model.py) | Supplied ResNet-18 model interface |
| [analysis/](analysis/) | Noise statistics and confusion matrix |
| [predictions/](predictions/) | Saved predictions from completed experiments |
| [results.json](results.json) | Recorded configuration and results |
| [report.md](report.md) | Task-by-task findings and limitations |

## Reproducing the completed work

Place the supplied dataset in the layout expected by [code/data_utils.py](code/data_utils.py), then run these commands from the repository root in a Python environment with the dependencies imported by the scripts:

```bash
python code/noise_profiling.py
python code/train_task2.py --dry_run
python code/train_task2.py --eval_only
```

The training configuration used seed 42, SGD with momentum 0.9 and weight decay 0.0005, cosine annealing over 60 epochs, batch size 128, random crop, and horizontal flip. See [code/README.md](code/README.md) for the original reproduction notes.
