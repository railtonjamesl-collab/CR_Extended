# CR-Extended

This repository contains code for extending confidence-region simulations from two-dimensional spatial fields to general-dimensional spatial fields, with particular focus on the three-dimensional case.

The code implements synthetic signal generation, smoothed Gaussian noise fields, threshold-boundary interpolation, Hausdorff distance calculations, and bootstrap-based empirical coverage experiments.

## Contents

* [`scripts/run_3d_coverage_experiment.py`](scripts/run_3d_coverage_experiment.py)
  Command-line script for running the main 3D empirical coverage experiment.

* [`src/cr_extended/`](src/cr_extended/)
  Source code for the reusable simulation and confidence-region functions.

  * [`signals.py`](src/cr_extended/signals.py)
    Functions for generating true signal fields, including ball/circle signals and gradient signals.

  * [`noise.py`](src/cr_extended/noise.py)
    Utilities for FWHM conversion, smoothed Gaussian noise generation, and simulated subject-level observations.

  * [`boundaries.py`](src/cr_extended/boundaries.py)
    Boundary detection and linear contour interpolation for threshold sets.

  * [`metrics.py`](src/cr_extended/metrics.py)
    Directed and symmetric Hausdorff distance calculations for point clouds.

  * [`bootstrap.py`](src/cr_extended/bootstrap.py)
    Bootstrap procedures for Bowring-style confidence bands and Hausdorff-distance confidence regions.

  * [`experiments.py`](src/cr_extended/experiments.py)
    Reusable experiment runners for empirical coverage simulations.

* [`tests/`](tests/)
  Unit tests for the core package functions.

## Mathematical Summary

The project studies empirical coverage of confidence regions for threshold boundaries of spatial fields.

Let `mu` be the true spatial signal and let `c` be a fixed threshold. The target set is

$$
A_c = {s : \mu(s) \geq c}.
$$

The target boundary is

$$
\partial A_c = {s : \mu(s) = c}.
$$

For each simulation repeat, the code generates subject-level observations

$$
Y_i(s) = \mu(s) + \varepsilon_i(s),
$$

where `epsilon_i` is a spatially smoothed Gaussian noise field.

The sample mean field is

$$
\hat{\mu}(s) = \frac{1}{n}\sum_{i=1}^{n}Y_i(s).
$$

The estimated threshold set is

$$
\hat{A}_c = {s : \hat{\mu}(s) \geq c}.
$$

The estimated boundary is then obtained by interpolating the contour where the sample mean field crosses the threshold `c`.

The repository currently focuses on bootstrap-based confidence regions for this estimated boundary. Empirical coverage is estimated by repeating the simulation many times and checking whether the true boundary is contained in the bootstrap confidence region.


## Data Convention

Spatial fields are stored as NumPy arrays using the convention

```python
field.shape == (N1, N2, ..., Nd)
```

where `d` is the spatial dimension.

A collection of subject-level observations is stored as

```python
instances.shape == (n_subject, N1, N2, ..., Nd)
```

The first axis indexes subjects, while the remaining axes correspond to spatial coordinates.

Boundary, contour, or surface points are represented as point clouds:

```python
boundary_points.shape == (n_points, d)
```

## Installation

Clone the repository:

```bash
git clone https://github.com/railtonjamesl-collab/CR_Extended.git
cd CR_Extended
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

For editable package-style imports, run:

```bash
pip install -e .
```

## Running the 3D Coverage Experiment

From the repository root, run:

```bash
python scripts/run_3d_coverage_experiment.py
```

The script prints a table of empirical coverage results and saves the coverage plot to

```text
results/figures/3d_coverage_experiment.png
```

## Example Usage

The main experiment runner can also be imported directly:

```python
from cr_extended.experiments import run_3d_coverage_experiment

df = run_3d_coverage_experiment(
    field_shape=(100, 100, 100),
    n_subject=[20, 50, 100],
    threshold=2,
    boot_rep=500,
    signal_type="circle",
    alpha=0.10,
    repeat=100,
)

print(df)
```

## Main Parameters

| Parameter     | Meaning                                                   |
| ------------- | --------------------------------------------------------- |
| `field_shape` | Shape of the spatial field, for example `(100, 100, 100)` |
| `n_subject`   | Number of subjects, or a list/array of sample sizes       |
| `threshold`   | Boundary/excursion threshold (c)                          |
| `boot_rep`    | Number of bootstrap repetitions                           |
| `signal_type` | Signal type; currently `"circle"` or `"gradient"`         |
| `alpha`       | Significance level                                        |
| `repeat`      | Number of repeated simulations                            |
| `signal_fwhm` | FWHM used to smooth the true signal                       |
| `noise_fwhm`  | FWHM used to smooth the simulated noise                   |
| `noise_scale` | Scale of the Gaussian noise                               |
| `radius`      | Radius of the ball signal when `signal_type="circle"`     |
| `magnitude`   | Signal magnitude inside the ball signal                   |
| `min_sig`     | Minimum value for the gradient signal                     |
| `max_sig`     | Maximum value for the gradient signal                     |
| `random_seed` | Optional random seed for reproducibility                  |
| `verbose`     | Whether to print progress during the experiment           |

## Requirements

The project uses the following Python packages:

* `numpy`
* `scipy`
* `matplotlib`
* `pandas`
* `pytest`

## Notes

Generated figures, cache files, virtual environments, and other local outputs should not be committed to Git. See [`.gitignore`](.gitignore) for the ignored files and folders.
