# ARGO

ARGO learns how to clean training data for tabular and text classification. A policy chooses a cleaning operation, and a neural selector chooses which examples to act on. This repository contains the core training pipeline and data preparation scripts. Datasets, trained checkpoints, and experiment outputs are excluded.

## Setup

Run these commands from the repository root on Linux or macOS.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-paper-repro.txt
python run_argo.py --help
```

## Configure the data

Use `--data-root` for a single dataset or `--path-manifest` for a JSON file that maps dataset names to local directories. Some built-in paths point to the original research server. Supply your own paths when running elsewhere.

For example, save the following as `paths.json` and replace the paths with your dataset directories.

```json
{
  "movie": "/data/movie",
  "agnews": "/data/agnews"
}
```

Check dataset availability before training.

```bash
python run_argo.py --audit-data --path-manifest paths.json
```

For raw data preparation, see `python prepare_text_data.py --help` for AG News and TREC, or `python prepare_tabular_data.py --help` for Iranian Churn and Smart Factory. Check that the requested seed and noise level match your prepared splits.

## Run an experiment

The examples below assume that the required data is available through `paths.json`. Choose one entry point per run.

| Entry point | Purpose |
| --- | --- |
| `run_argo.py` | Run the full three-stage pipeline with configurable training and evaluation settings. |
| `run_tabular_noise_reward.py` | Use noise reduction in the reward and validation-based early stopping for Movie, Tax, Iranian Churn, or Smart Factory. |
| `run_text_argo_low_loss.py` | Initialize text selectors using examples with low classification loss. |

### Tabular classification

```bash
python run_tabular_noise_reward.py --dataset movie --path-manifest paths.json --seed 61 --device cpu --output-root outputs/movie
```

Movie uses real-world noise. For synthetic noise, use `--noise-rate` with a supported percentage such as `30`. The tabular runner defaults to a 32/16-unit MLP during cleaning and a fresh 128/64-unit MLP for final evaluation.

### Text classification

```bash
python run_text_argo_low_loss.py --dataset agnews --path-manifest paths.json --seed 61 --noise-rate 30 --output-root outputs/agnews
```

Use `--validation-only` with the main or text runner to skip test scoring. Inspect `summary.json` in the run directory for metrics, configuration, and stage logs.

## How training works

1. **Warm up the selectors.** Initialize the selection heads from detector results or low-loss examples. Each selection head has two hidden layers of 64 and 32 units, each followed by ReLU.
2. **Refine the selectors.** Freeze the PPO policy and cycle through the available cleaning operations. The default is three rounds.
3. **Train jointly.** Update the PPO policy and the selectors invoked by its actions. The default budget is 100 steps.

The three stages are coordinated in [trainer.py](argo/governance/trainer.py). See [selectors](argo/selectors/) for sample selection and correction, [rl](argo/rl/) for the environment and PPO agent, [models](argo/models/) for downstream models and state encoding, and [data](argo/data/) for dataset loading and preprocessing.
