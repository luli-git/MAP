# MAP: Low-compute Model Merging with Amortized Pareto Fronts via Quadratic Approximation

<div align="center">
  <img src="assets/map_logo.jpeg" alt="MAP Logo" width="200"/>
</div>

<p align="center">
  <a href="https://arxiv.org/abs/2406.07529">
    <img src="https://img.shields.io/badge/arXiv-2406.07529-b31b1b.svg" alt="arXiv"/>
  </a>
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue.svg" alt="Python 3.9+"/>
</p>

Official implementation of [**MAP: Low-compute Model Merging with Amortized Pareto Fronts via Quadratic Approximation**](https://arxiv.org/abs/2406.07529).

---

## Repository Structure

```text
MAP/
├── map/                   # Core Python package
│   ├── cli.py             # CLI argument parser
│   ├── core.py            # Quadratic surrogate, NSGA-III Pareto front, Bayesian MAP
│   ├── evaluation.py      # Zero-shot evaluators and scaling evaluation loops
│   ├── merging.py         # Task-vector model merging utilities
│   ├── runner.py          # MAPRunner orchestrating map / bayesian / nested modes
│   ├── sampling.py        # Scaling coefficient sampling strategies
│   └── utils.py           # I/O, plotting, coordinate transforms, helpers
├── configs/               # Example preference weight YAML configs
├── assets/                # Figures and diagrams
├── tests/                 # Unit tests
├── run_MAP.py             # Top-level CLI entrypoint (or run `python -m map`)
├── environment.yaml       # Minimal conda environment
├── requirements.txt       # Pip dependencies
└── pyproject.toml         # Package metadata and tooling configuration
```

---

## Quick Start

### 1. Install Dependencies

Using **pip** (recommended):

```bash
pip install -r requirements.txt
```

Or using **conda**:

```bash
conda env create -f environment.yaml
conda activate map
```

### 2. Clone Task Vectors

We use the zero-shot task vectors and datasets from `mlfoundations/task_vectors`:

```bash
git clone https://github.com/mlfoundations/task_vectors
```

### 3. Run MAP

You can run via `run_MAP.py` or `python -m map`, choosing one of the three methods (`map`, `nested`, `bayesian`):

```bash
python run_MAP.py --method nested
# or
python -m map --method map
```

Run `python run_MAP.py --help` to see all available flags.

### Example: 8-Task Nested Merging

```bash
python run_MAP.py \
  --method nested \
  --zeroshot-merge-models SUN397Val CarsVal DTDVal SVHNVal EuroSATVal GTSRBVal RESISC45Val MNISTVal \
  --zeroshot-eval-datasets SUN397Val CarsVal DTDVal SVHNVal EuroSATVal GTSRBVal RESISC45Val MNISTVal \
  --preference configs/example_preference_8task.yaml \
  --results-path nested_experiments8
```

Example preference file ([configs/example_preference_8task.yaml](configs/example_preference_8task.yaml)):

```yaml
SUN397Val: 1
CarsVal: 2
DTDVal: 6
SVHNVal: 5
EuroSATVal: 4
GTSRBVal: 3
RESISC45Val: 7
MNISTVal: 8
```

---

## CLI Arguments

### MAP Options
* `--method`: Method to run: `map`, `nested`, or `bayesian` (default: `nested`).
* `--pretrained-checkpoint`: Path to pretrained backbone checkpoint (default: `/checkpoints/ViT-B-32/zeroshot.pt`).
* `--openclip-cachedir`: Directory for caching OpenCLIP models (default: `.cache/open_clip`).
* `--results-path`: Directory for storing Pareto fronts, surrogate parameters, and plots (default: `nested_experiments4`).
* `--points` (alias `--point`): Number of sampled scaling points for fitting the quadratic surrogate (defaults to `(d + 1) * (d + 2)` for `map` and `20` per stage for `nested`).
* `--metric-type`: Evaluation metric to optimize: `accuracy` or `loss` (default: `accuracy`).
* `--exp-id`: Experiment ID for logging (default: hexadecimal timestamp).
* `--zeroshot-eval-datasets`: Space-separated list of datasets for zero-shot evaluation (default: `SUN397Val CarsVal DTDVal SVHNVal`).
* `--zeroshot-merge-models`: Space-separated list of task models to merge (default: `SUN397Val CarsVal DTDVal SVHNVal`).

### Nested Merging Options (`--method nested`)
* `--preference`: Path to a YAML/JSON preference weights file (default: `configs/example_preference.yaml`).
* `--single-task-accuracy`: Optional path to a YAML/JSON file mapping custom task names to single-task validation accuracies (used to determine pairwise merge order; overrides the built-in ViT-B-32 defaults).

### Bayesian MAP Options (`--method bayesian`)
* `--bayes-iter`: Total number of Bayesian MAP stages (default: `3`).
* `--bayes-initial-pts`: Number of initial points sampled before Bayesian updates (defaults to `max(15, (d + 1) * (d + 2) // 2 + 1)`).
* `--bayes-update-pts`: Number of new points sampled per Bayesian update iteration (default: `10`).

### Task Arithmetic / Backbone Options
* `--data-location`: Root directory for evaluation datasets (default: `/data`).
* `--eval-datasets`: Comma-separated datasets for evaluation, e.g. `MNIST,EuroSAT`.
* `--train-dataset`: Comma-separated dataset(s) to patch/train on.
* `--exp_name`: Experiment name for organization.
* `--results-db`: Path to store results database.
* `--model`: Backbone architecture, e.g. `RN50`, `ViT-B-32` (default: `ViT-B-32`).
* `--batch-size`: Batch size (default: `128`).
* `--lr`: Learning rate (default: `0.001`).
* `--wd`: Weight decay (default: `0.1`).
* `--ls`: Label smoothing (default: `0.0`).
* `--warmup_length`: Learning rate warmup steps (default: `500`).
* `--epochs`: Number of training epochs (default: `10`).
* `--load`: Comma-separated classifier checkpoint path(s) to load.
* `--save`: Directory for task/merged checkpoints (default: `/checkpoints/ViT-B-32`).
* `--cache-dir`: Directory for caching features and encoder.

---

## Overview

<p align="center">
  <img src="assets/main_fig.png" alt="MAP Overview" width="100%"/>
</p>

The overall process of MAP under 2 tasks:
1. Select tasks and their corresponding task vectors.
2. Sample a few scaling weights $c$ to query the task metrics.
3. Fit a quadratic surrogate model to approximate the mapping $c \rightarrow \text{metrics}$.
4. Use NSGA-III (or another multi-objective optimizer) to compute amortized Pareto fronts.

- **Figure (a)**: Contour plots of the actual accuracy landscape for ViT models obtained from 100 uniformly sampled scaling coefficients evaluated on SUN397 and Cars.
- **Figure (b)**: Contour plots of the fitted quadratic functions. Red lines represent the Pareto front in the decision variable $(c_1, c_2)$ space.
- **Figure (c)**: Example Pareto front comparing grid search (ground truth), MAP predicted (amortized), and MAP re-evaluated (real) fronts. Yellow lines denote single-task fine-tuned model accuracies.

---

## Examples

### Pareto Fronts Obtained by MAP vs. Baselines

<table>
  <tr>
    <td>
      <img src="assets/dtd_cars_with_baselines.png" alt="DTD and Cars" width="320"/>
    </td>
    <td>
      <img src="assets/sun397_cars_with_baselines.png" alt="SUN397 and Cars" width="320"/>
    </td>
    <td>
      <img src="assets/sun397_dtd_with_baselines.png" alt="SUN397 and DTD" width="320"/>
    </td>
  </tr>
</table>

### Nested Merging

Given a preference weight vector `[a, b, c, d]` (e.g. [configs/example_preference.yaml](configs/example_preference.yaml)):

1. Based on single-task validation performance, merge Cars and SVHN using their amortized Pareto front and preference `[a, b]`.
2. Merge SUN397 and DTD using their amortized Pareto front and preference `[c, d]`.
3. Merge the resulting `Cars+SVHN` and `SUN397+DTD` models using their amortized Pareto front and combined preference `[a + b, c + d]`.

<table>
  <tr>
    <td align="center">
      <img src="assets/nested_cars_svhn_pf.png" alt="Merge Cars and SVHN" width="300"/>
      <br/>
      Merge Cars and SVHN Models
    </td>
    <td align="center">
      <img src="assets/nested_sun397_dtd_pf.png" alt="Merge SUN397 and DTD" width="300"/>
      <br/>
      Merge SUN397 and DTD Models
    </td>
    <td align="center">
      <img src="assets/nested_sun397_dtd_cars_svhn_pf.png" alt="Merge SUN397+DTD and Cars+SVHN" width="280"/>
      <br/>
      Merge SUN397+DTD and Cars+SVHN Models
    </td>
  </tr>
</table>

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
# or with pytest
pytest
```

---

## Citation

If you find MAP useful for your research and applications, please cite:

```bibtex
@article{li2024map,
  title={MAP: Low-compute Model Merging with Amortized Pareto Fronts via Quadratic Approximation},
  author={Li, Lu and Zhang, Tianyu and Bu, Zhiqi and Wang, Suyuchen and He, Huan and Fu, Jie and Wu, Yonghui and Bian, Jiang and Chen, Yong and Bengio, Yoshua},
  journal={arXiv preprint arXiv:2406.07529},
  year={2024}
}
```
