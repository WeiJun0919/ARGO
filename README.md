# ARGO

**Learning to clean training data for tabular and text classification**

[Method](#method) · [Installation](#installation) · [Data preparation](#data-preparation) · [Experiments](#experiments) · [Evaluation](#evaluation)

ARGO learns two complementary decisions during data cleaning. A policy selects a cleaning operation, and an operation-specific neural selector identifies the training examples to which it applies. The downstream classifier provides feedback on the effect of these decisions.

This repository contains the core ARGO implementation and experiment scripts. Datasets, pretrained weights, and experiment outputs are not included.

## Method

The [training procedure](argo/governance/trainer.py) consists of three stages.

| Stage | Objective | Procedure |
| --- | --- | --- |
| I. Initialization | Obtain an initial selection policy for each operation | Warm up the selectors using ED2/ILDE estimates or low-loss examples. |
| II. Selector refinement | Improve individual selectors under a fixed operation schedule | Freeze the PPO policy and cycle through each available operation three times by default. |
| III. Joint optimization | Learn which operations to apply and which examples to select | Update the PPO policy and the invoked selectors for up to 100 steps by default. |

Each [selection head](argo/selectors/neural_selector.py) maps four input features to a scalar logit through two hidden layers of 64 and 32 units, respectively, each followed by a ReLU activation. The [downstream classifier](argo/models/downstream_model.py) is trained separately. Its architecture depends on the task and experiment configuration.

## Installation

Run the following commands in a POSIX shell. The [dependency file](requirements-paper-repro.txt) pins PyTorch 2.4.0, NumPy 1.26.4, pandas 2.2.2, and scikit-learn 1.5.1.

```bash
git clone https://github.com/WeiJun0919/ARGO.git
cd ARGO
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-paper-repro.txt
python run_argo.py --help
```

## Data preparation

Obtain the datasets independently. The commands below assume that local data reside under `data/`. Pass `--data-root` to override the original server paths for a single dataset. For multiple datasets, use `--path-manifest paths.json` with a JSON object mapping dataset identifiers to local directories.

### Tabular data

The [tabular runner](run_tabular_noise_reward.py) supports Movie (`movie`), Tax (`tax`), Iranian Churn (`iranian_churn`), and Smart Factory (`smart_factory`). Movie contains real-world errors. The other three experiments use injected noise.

- For Movie and Tax, supply existing splits that follow the [dataset loader](argo/data/paper_registry.py). The preparation script does not generate these datasets.
- For Iranian Churn and Smart Factory, use [prepare_tabular_data.py](prepare_tabular_data.py). Run `python prepare_tabular_data.py --help` for the required source paths and split options.

### Text data

[prepare_text_data.py](prepare_text_data.py) prepares AG News and TREC together. It requires both datasets even when the subsequent experiment uses only one.

| Input | Expected format |
| --- | --- |
| AG News training file | CSV with a header containing `text` and zero-based `label` columns |
| AG News test file | Headerless CSV with one-based class labels, titles, and descriptions, in that order |
| TREC directory | `train_clean.csv`, `validation_clean.csv`, and `test_clean.csv` |

```bash
python prepare_text_data.py \
  --ag-train data/raw/agnews/train.csv \
  --ag-test data/raw/agnews/test.csv \
  --trec-root data/raw/trec \
  --output-root data/prepared/seed_61 \
  --seed 61 --noise-rate 30
```

The script reserves a stratified 20% of the AG News training examples for validation. For each dataset, the loader expects `noise_30/train_noisy.csv`, `validation_clean.csv`, and `test_clean.csv` under the prepared dataset directory. Use a separate output directory for each seed.

## Experiments

[run_argo.py](run_argo.py) is the general entry point. The following commands specify two task-specific configurations. Use matching preparation and training seeds for synthetic noise experiments.

### Movie

```bash
python run_tabular_noise_reward.py \
  --dataset movie --data-root data/movie \
  --seed 61 --device cpu \
  --output-root outputs/movie_seed61
```

This configuration estimates noisy examples with ED2/ILDE, incorporates noise reduction into the reward, and enables validation-based early stopping. Use a new or empty output directory for each run. The noise-rate argument does not inject additional errors into Movie.

| Default setting | General tabular entry point | Tabular noise-reward entry point |
| --- | --- | --- |
| MLP hidden widths during cleaning | 128, 64 | 32, 16 |
| MLP hidden widths at final evaluation | 128, 64 | 128, 64 |
| Per-operation budget | 4% | 4% |
| Stage III step limit | 100 | 100 |

### AG News

```bash
python run_text_argo_low_loss.py \
  --dataset agnews --data-root data/prepared/seed_61/agnews \
  --seed 61 --noise-rate 30 \
  --output-root outputs/text
```

The [text runner](run_text_argo_low_loss.py) initializes selectors with low-loss examples. To run TREC with the same preparation settings, change the dataset identifier to `trec` and the data root to `data/prepared/seed_61/trec`.

## Evaluation

Select checkpoints using validation performance. For development runs, append `--validation-only` to the general or text command to skip test scoring. Evaluate on the held-out test set after fixing the configuration.

The runner writes results under `<output-root>/<dataset>/noise_<rate>/seed_<seed>/`. For the AG News example, the directory is `outputs/text/agnews/noise_30/seed_61/`.

| File | Contents |
| --- | --- |
| `run_config.json` | Run arguments and model configuration |
| `summary.json` | Stage summaries, timing, validation metrics, and test accuracy when evaluated |

Distinguish `best_validation_accuracy` during cleaning from `final_validation_accuracy` after final training. Report `test_accuracy` for the held-out evaluation. For comparisons across runs, record the Git revision, data split, noise rate, random seeds, and downstream model widths.
