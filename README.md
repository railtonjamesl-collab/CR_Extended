# CR_Extended

Extending the confidence-region project from 2D spatial fields to general-dimensional fields, with particular focus on the 3D case.

## Repository structure

```text
CR_Extended/
├── README.md
├── requirements.txt
├── pyproject.toml
├── src/
│   └── cr_extended/
│       ├── signals.py       # true signal fields
│       ├── noise.py         # FWHM conversion, Gaussian noise, simulated instances
│       ├── boundaries.py    # boundary detection and contour interpolation
│       ├── metrics.py       # Hausdorff distances
│       ├── bootstrap.py     # Bowring and Hausdorff bootstrap methods
│       └── experiments.py   # reusable experiment runners
├── scripts/
│   └── run_3d_coverage_experiment.py
├── tests/
└── results/
    └── figures/
```

## Data convention

Throughout the code, spatial fields are stored as NumPy arrays using the following convention:

```python
field.shape == (N1, N2, ..., Nd)
```

where `d` is the spatial dimension.

A collection of subject-level observations is stored as:

```python
instances.shape == (n_subject, N1, N2, ..., Nd)
```

The first axis indexes subjects, while the remaining axes correspond to spatial coordinates.

Boundary, contour, or surface points are represented as point clouds:

```python
boundary_points.shape == (n_points, d)
```

## Installation

Create and activate a virtual environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

For editable package-style imports, run:

```bash
pip install -e .
```

## Running the 3D experiment

From the repository root:

```bash
python scripts/run_3d_coverage_experiment.py
```

The script saves figures to:

```text
results/figures/
```

## Main parameters

| Parameter | Meaning |
|---|---|
| `field_shape` | Shape of the spatial field, e.g. `(100, 100, 100)` |
| `n_subject` | Number of subjects, or a list/array of sample sizes |
| `threshold` | Boundary/excursion threshold |
| `boot_rep` | Number of bootstrap repetitions |
| `signal_type` | Either `"circle"` or `"gradient"` |
| `alpha` | Significance level |
| `repeat` | Number of repeated simulations |

## Notes

Generated files, cache files, and local environments should not be committed to Git. See `.gitignore`.
