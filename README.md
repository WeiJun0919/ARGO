# ARGO

**Adaptive and Fine-Grained Data Governance via Hierarchical Reinforcement Learning**

Jun Wei, Shuang Hao, and Yingqi Mu · Beijing Jiaotong University

[Method](#method) · [Experimental scope](#experimental-scope) · [Setup](#setup) · [Running an experiment](#running-an-experiment) · [Evaluation](#evaluation)

ARGO formulates data governance as a sequence of decisions. A high-level policy chooses **which operation to apply** as the training data and downstream model evolve. An operation-specific selector decides **which examples to modify** and, for relabeling and feature repair, **how to correct them**.

The paper evaluates ARGO on 11 datasets across three modalities. Tabular data are the primary focus, accounting for seven datasets. The same hierarchical framework also supports image and text classification.

## Method

The governance state combines global statistics, operation-specific signals, decision history, and changes over time. An adaptive gate weights operation-specific signals before the high-level policy selects an action. The low-level selectors rank candidates for **Remove**, **Relabel**, **Repair**, or **Augment**. The available operations depend on the task.

[Training](argo/governance/trainer.py) proceeds in three stages.

1. **Warm-up.** Train the selectors on examples constructed by introducing controlled errors into high-confidence clean data.
2. **Selector refinement.** Freeze the high-level policy and gate, cycle through the operations, and update the active selector using downstream feedback.
3. **Joint optimization.** Train the policy, gate, and selectors together so that operation choices and sample-level decisions adapt to one another.

The low-level selection networks use two ReLU hidden layers of 64 and 32 units.
Relabel and Repair have separate correction networks with the same hidden-layer
widths. Relabel uses downstream and out-of-fold class probabilities and the
observed label to propose a residual class correction with an abstention gate.
Repair uses the original feature values, a masked context view, and the repair
mask to predict bounded numeric residuals or valid categorical values. The
Movie language repair path also restricts proposals to schema-declared
code-to-name equivalents. Dataset-specific training annotations and clean
references are not inputs to this correction path.

ARGO combines [proxy estimates of validation performance](argo/governance/proxy_reward/) with [differential training](argo/models/downstream_model.py) to reduce the cost of repeated evaluation and retraining. The paper also studies optional human feedback.

## Experimental scope

Table 2 of the paper groups datasets by modality and noise source. The final column describes the downstream classifiers in this repository.

| Modality | Datasets | Noise source | Downstream classifier |
| --- | --- | --- | --- |
| **Tabular** | Movie, Animal, EEG, Titanic | Real-world errors | MLP |
| **Tabular** | Tax, Iranian Churn, Smart Factory | Six synthetic corruption types | MLP |
| Image | Clothing-1M | Real-world errors | Separate pipeline required |
| Image | CIFAR-100 | Label noise and class imbalance | ResNet-50 pretrained on ImageNet |
| Text | AG News, TREC | Label noise and class imbalance | Linear classifier with logistic loss |

**Split protocol.** For datasets without an official split, the paper uses 70% of the data for training, 10% for validation, and 20% for testing. When an official train/test split lacks a validation set, 20% of the training examples are reserved for validation. Test labels are used only for evaluation.

**Noise injection.** Synthetic corruption affects only the training split. The total corruption rate is 10%, 20%, 30%, 40%, or 50%, divided evenly among the applicable noise types. The six tabular corruptions are missing values, categorical value swaps, numerical outliers, class imbalance, functional dependency violations, and asymmetric label noise.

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

Use [run_argo.py](run_argo.py) for all three modalities. The Movie example sets a **5% per-operation budget**. Each operation can process up to 5% of the current training set. Replace `data/movie` with your prepared dataset directory.

```bash
python run_argo.py \
  --dataset movie --data-root data/movie \
  --seed 61 --budget-ratio 0.05 \
  --device cpu --output-root outputs
```

The [dataset registry](argo/data/paper_registry.py) accepts `movie`, `animal`, `eeg`, `titanic`, `tax`, `iranian_churn`, `smart_factory`, `cifar100`, `agnews`, and `trec` for these runs. To change tasks, replace `--dataset` and `--data-root` together. For injected noise, set `--noise-rate` to the prepared percentage (`10`, `20`, `30`, `40`, or `50`). For example, `--noise-rate 30` selects a 30% noise setting. This argument does not inject additional errors into Movie.

Both runners default to a 5% per-operation budget. The tabular noise-reward script accepts values in `(0, 0.05]`.

The general runner uses a 128/64-unit MLP for both cleaning and final evaluation on tabular data. Two convenience scripts configure the same three-stage procedure for specific experimental settings.

| Entry point | Configuration |
| --- | --- |
| [run_tabular_noise_reward.py](run_tabular_noise_reward.py) | Enables a noise-reduction reward and validation-based early stopping for Movie, Tax, Iranian Churn, and Smart Factory. Uses a 32/16-unit MLP during cleaning and a fresh 128/64-unit MLP for evaluation. |
| [run_text_argo_low_loss.py](run_text_argo_low_loss.py) | Initializes selectors using low-loss examples for AG News and TREC. |
| [run_paper_reproduction.py](run_paper_reproduction.py) | Runs the full paper configuration with optional saved dataset artifacts. |
| [run_paper_reproduction_prepared.py](run_paper_reproduction_prepared.py) | Runs the prepared Movie split through the paper configuration. |

## Evaluation

Section 6.1 reports two metrics.

- **Downstream classification accuracy** is the fraction of held-out test examples classified correctly after governance.
- **End-to-end governance time** is the elapsed wall-clock time from loading the corrupted training data through writing the final cleaned dataset. Individual stage timings cover only parts of this interval.

Use validation performance to select checkpoints. Append `--validation-only` to the general runner to skip test scoring during development. Evaluate on the held-out test set after fixing the configuration.

Results are written to `<output-root>/<dataset>/noise_<rate>/seed_<seed>/`. The directory name records the configured noise argument even for real-world datasets.

| Output | Interpretation |
| --- | --- |
| `run_config.json` | Experiment arguments and model configuration |
| `summary.json` | Stage summaries, timing, and predictive performance |

In `summary.json`, `best_validation_accuracy` records the best validation score during cleaning, while `final_validation_accuracy` measures the final classifier. Use `test_accuracy` for held-out performance when test evaluation is enabled. For reproducible comparisons, report the code revision, data split, noise setting, seeds, cleaning budget, and downstream model configuration.
