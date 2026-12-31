# ARGO

**Learning to clean training data across tabular, text, and image classification tasks**

[Method](#method) · [Experimental scope](#experimental-scope) · [Setup](#setup) · [Running an experiment](#running-an-experiment) · [Evaluation](#evaluation)

ARGO learns **which cleaning operation to apply** and **which training examples to modify**. A policy selects an operation based on the current state of the dataset and the history of previous decisions. An operation-specific neural selector then identifies candidate examples. Feedback from the downstream task guides subsequent decisions.

**Tabular data are the primary focus of this work.** The experimental setting covers seven tabular datasets with real-world errors or injected noise. ARGO applies the same decision process to text and image classification by adapting the data representation, available operations, and downstream classifier to each task.

## Method

The [training procedure](argo/governance/trainer.py) separates learning to select examples from learning to schedule cleaning operations.

| Stage | What is learned | Training procedure |
| --- | --- | --- |
| I. Initialization | Initial selection scores | Warm up the selectors using detector estimates or low-loss examples. |
| II. Selector refinement | Which examples to select for each operation | Freeze the operation policy and cycle through the available operations. Each selector receives three turns by default. |
| III. Joint optimization | Which operation to apply and which examples to select | Optimize the operation policy with proximal policy optimization (PPO) and update the invoked selectors. The default limit is 100 steps. |

Each [selection head](argo/selectors/neural_selector.py) maps four input features to a scalar logit through two hidden layers of 64 and 32 units, respectively, each followed by a ReLU activation. These dimensions describe the selector. The [downstream model](argo/models/downstream_model.py) depends on the classification task.

## Experimental scope

The [dataset registry](argo/data/paper_registry.py) maps dataset identifiers to loaders. The table lists the configurations available through the shared experiment runner.

| Data modality | Dataset identifiers | Default downstream classifier |
| --- | --- | --- |
| **Tabular** | `movie`, `animal`, `eeg`, `titanic`, `tax`, `iranian_churn`, `smart_factory` | Multilayer perceptron (MLP) |
| Text | `agnews`, `trec` | Linear classifier trained with logistic loss |
| Image | `cifar100` | ResNet-50 pretrained on ImageNet |

Movie, Animal, EEG, and Titanic contain real-world errors. The remaining tabular datasets use controlled noise injection. For experiments with injected noise, the requested noise level and seed must match the prepared data.

## Setup

Clone the repository and install the pinned dependencies in a virtual environment.

```bash
git clone https://github.com/WeiJun0919/ARGO.git
cd ARGO
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-paper-repro.txt
python run_argo.py --help
```

The [requirements file](requirements-paper-repro.txt) pins PyTorch 2.4.0, NumPy 1.26.4, pandas 2.2.2, and scikit-learn 1.5.1. The default image backbone additionally requires a compatible TorchVision installation and access to pretrained weights.

### Data requirements

The repository contains code only. Obtain the datasets and prepare the required splits before running an experiment. Use `--data-root` to specify a local dataset directory or `--path-manifest` to supply a JSON mapping from dataset identifiers to directories.

| Resource | Purpose |
| --- | --- |
| [Dataset loaders](argo/data/paper_registry.py) | Specify the expected files and split checks for each dataset, including the existing Movie, Animal, EEG, Titanic, and Tax splits. |
| [Tabular preparation](prepare_tabular_data.py) | Generate the Iranian Churn and Smart Factory splits from their source files. |
| [Text preparation](prepare_text_data.py) | Prepare AG News and TREC together from the supplied training, validation, and test sources. |

For CIFAR-100, supply the Python distribution and the corresponding split and noise artifacts. The loader reads `fit_indices.npy`, `val_indices.npy`, and `noise_<rate>/train_noise.npz` from `<PREPARED_INJECTED_ROOT>/cifar100/seed_<seed>/`. Set `PREPARED_INJECTED_ROOT` in the [registry](argo/data/paper_registry.py) to the local artifact directory. The raw data path alone is insufficient. Clothing-1M requires a separate feature extraction pipeline and is unavailable through this runner.

## Running an experiment

Use [run_argo.py](run_argo.py) for all three modalities. The following example runs the full procedure on Movie. Replace `data/movie` with your prepared dataset directory.

```bash
python run_argo.py \
  --dataset movie --data-root data/movie \
  --seed 61 --budget-ratio 0.04 \
  --stage2-steps-per-action 3 --stage3-steps 100 \
  --device cpu --output-root outputs
```

To change tasks, replace `--dataset` and `--data-root` together. For injected noise, set `--noise-rate` to the prepared percentage (`10`, `20`, `30`, `40`, or `50`). For example, `--noise-rate 30` selects a 30% noise setting. This argument does not inject additional errors into Movie.

The general runner uses a 128/64-unit MLP for both cleaning and final evaluation on tabular data. Two convenience scripts configure the same three-stage procedure for specific experimental settings.

| Entry point | Configuration |
| --- | --- |
| [run_tabular_noise_reward.py](run_tabular_noise_reward.py) | Enables a noise-reduction reward and validation-based early stopping for Movie, Tax, Iranian Churn, and Smart Factory. Uses a 32/16-unit MLP during cleaning and a fresh 128/64-unit MLP for evaluation. |
| [run_text_argo_low_loss.py](run_text_argo_low_loss.py) | Initializes selectors using low-loss examples for AG News and TREC. |

## Evaluation

Use validation performance to select checkpoints. Append `--validation-only` to the general runner to skip test scoring during development. Evaluate on the held-out test set after fixing the configuration.

Results are written to `<output-root>/<dataset>/noise_<rate>/seed_<seed>/`. The directory name records the configured noise argument even for real-world datasets.

| Output | Interpretation |
| --- | --- |
| `run_config.json` | Experiment arguments and model configuration |
| `summary.json` | Stage summaries, timing, and predictive performance |

In `summary.json`, `best_validation_accuracy` records the best validation score during cleaning, while `final_validation_accuracy` measures the final classifier. Use `test_accuracy` for held-out performance when test evaluation is enabled. For reproducible comparisons, report the code revision, data split, noise setting, seeds, cleaning budget, and downstream model configuration.
