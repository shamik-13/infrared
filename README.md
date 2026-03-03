# NIR Spectroscopy — Wood Moisture Prediction Pipeline

Predict wood moisture content from near-infrared (NIR) spectral data. Built for a [SIGNATE competition](https://signate.jp/) where **train and test sets contain completely different wood species**, requiring models that generalize across species boundaries.

## Quick Start

```bash
# Install dependencies
uv sync

# Run an experiment
uv run python run.py --config configs/sg_pls.yaml

# Results appear in output/<timestamp>_<name>/
```

## Project Structure

```
infrared/
├── run.py                       # CLI entry point
├── pyproject.toml
├── configs/                     # Experiment configs (YAML)
│   ├── sg_pls.yaml
│   ├── snv_sg_pca_pls.yaml
│   └── msc_sg_pca_pls.yaml
├── src/
│   ├── interfaces.py            # ABCs defining the plugin contracts
│   ├── data_loader.py           # Reads train/test CSVs
│   ├── preprocessing.py         # SNV, MSC, Savitzky-Golay
│   ├── dim_reduction.py         # PCA, NoReduction (passthrough)
│   ├── modeling.py              # PLS regression
│   ├── evaluation.py            # GroupKFold CV + metrics
│   ├── registry.py              # Maps config strings -> classes
│   ├── runner.py                # Pipeline orchestration
│   └── utils.py                 # Experiment dirs, logging, I/O
├── raw_data/                    # Competition data (not committed)
│   ├── train.csv                # 1322 samples, 1555 spectral features + target
│   ├── test.csv                 # 550 samples, 1555 spectral features
│   └── sample_submit.csv        # Submission format reference
└── output/                      # Experiment runs (timestamped)
```

## Architecture

### Design Principles

1. **Plugin architecture** — Every pipeline stage (preprocessing, dimensionality reduction, modeling) implements an abstract interface. Swap components by editing a YAML config, not code.
2. **Config-driven experiments** — Each run is defined by a single YAML file specifying which components to use and their parameters. No hardcoded hyperparameters in source code.
3. **Reproducible by default** — Every run saves its config, metrics, logs, and predictions in a timestamped directory. You can always trace back what produced a given submission.

### Pipeline Flow

```
Load data (data_loader)
  -> Preprocess spectra (preprocessing)    # SNV, MSC, SG derivative, etc.
    -> Reduce dimensions (dim_reduction)   # PCA or passthrough
      -> Train model (modeling)            # PLS, Ridge, XGBoost, etc.
        -> Evaluate via CV (evaluation)    # GroupKFold on species
          -> Predict test set
            -> Save submission + artifacts (utils)
```

The runner (`src/runner.py`) orchestrates this flow. It:
1. Creates a timestamped experiment directory
2. Loads data
3. Instantiates components from config via the registry
4. Runs cross-validation (deep-copying components per fold to prevent state leakage)
5. Trains a final model on all training data
6. Predicts on the test set (clips negatives to 0)
7. Saves everything

### The Three Interfaces

All swappable components implement one of three ABCs defined in `src/interfaces.py`:

**Preprocessor** — Transforms spectral matrices. Has an optional `fit()` (no-op by default for stateless transforms like SNV/SG) and a required `transform()`. MSC overrides `fit()` to learn a reference spectrum from training data.

```python
class Preprocessor(ABC):
    def fit(self, spectra: np.ndarray) -> "Preprocessor": ...      # optional
    def transform(self, spectra: np.ndarray) -> np.ndarray: ...     # required
```

**DimensionReducer** — Reduces feature count. Has `fit(X, y)` (y is passed for supervised reducers) and `transform(X)`.

```python
class DimensionReducer(ABC):
    def fit(self, X, y=None) -> "DimensionReducer": ...
    def transform(self, X) -> np.ndarray: ...
```

**Model** — Regression model with `fit(X, y)` and `predict(X)`.

```python
class Model(ABC):
    def fit(self, X, y) -> "Model": ...
    def predict(self, X) -> np.ndarray: ...
```

### Why GroupKFold?

The competition's defining challenge is that train and test species don't overlap. Standard KFold would leak species-specific patterns into the validation set, giving falsely optimistic scores. GroupKFold on `species_number` holds out entire species per fold, simulating the real test scenario. With 13 train species and 5 folds, each fold holds out 2-3 species.

This is controlled by `cv.group_by_species` in the config. Set to `false` to use standard KFold instead.

### Why NoReduction Exists

PLS regression has built-in dimensionality reduction (it extracts latent variables internally). When using PLS directly on preprocessed spectra, external PCA is unnecessary — PLS works best on the full spectral matrix. `NoReduction` is a passthrough that lets the config say "skip dim reduction" without special-casing in the runner.

### Why Deep Copy in CV

Each fold must have a completely fresh instance of preprocessors, reducers, and models. Without deep copying, state from one fold (e.g., MSC's reference spectrum, PCA's components) would leak into subsequent folds, producing unreliable metrics.

## Adding a New Component

Adding a component is a two-step process: implement the interface, register it.

### Example: Adding Ridge Regression

**Step 1** — Implement the `Model` interface in `src/modeling.py`:

```python
from sklearn.linear_model import Ridge
from src.interfaces import Model

class RidgeModel(Model):
    def __init__(self, alpha: float = 1.0):
        super().__init__(alpha=alpha)
        self.alpha = alpha
        self.model_ = None

    def fit(self, X, y):
        self.model_ = Ridge(alpha=self.alpha)
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)
```

**Step 2** — Register it in `src/registry.py`:

```python
from src.modeling import PLSModel, RidgeModel

MODELS = {
    "pls": PLSModel,
    "ridge": RidgeModel,  # add this line
}
```

**Step 3** — Use it in a config:

```yaml
model:
  name: ridge
  params:
    alpha: 1.0
```

That's it. The runner, evaluation, and all other code remain untouched.

### Example: Adding a New Preprocessor

Same pattern. Implement `Preprocessor.transform()`, optionally override `fit()` if your preprocessor is stateful (needs to learn something from training data), register it in `PREPROCESSORS`, and reference it in a config.

### Example: Adding a New Reducer

Implement `DimensionReducer.fit()` and `.transform()`, register in `REDUCERS`.

## Config Format

```yaml
experiment_name: my_experiment       # used in output folder name
data_dir: raw_data                   # path to train.csv / test.csv
output_dir: output                   # base output directory
random_state: 42                     # for reproducibility

# Preprocessing steps, applied in order. Each is {name, params}.
preprocessing:
  - name: snv
    params: {}
  - name: savgol
    params:
      window_length: 11
      polyorder: 2
      deriv: 1

# Dimensionality reduction. Use "none" to skip.
dim_reduction:
  name: pca
  params:
    n_components: 20

# Regression model.
model:
  name: pls
  params:
    n_components: 10

# Cross-validation settings.
cv:
  n_splits: 5
  group_by_species: true             # GroupKFold on species (recommended)
```

Preprocessing steps are chained in order — the output of one feeds into the next.

## Experiment Output

Each run creates: `output/<YYYYMMDD_HHMMSS>_<experiment_name>/`

```
output/20260303_094558_sg_pls/
├── config.yaml              # exact config used (for reproducibility)
├── metrics.json             # mean CV metrics: rmse, mae, r2, max_error (with _std)
├── fold_metrics.json        # per-fold breakdown (list of 5 metric dicts)
├── train_metrics.json       # final model's fit on full training set
├── oof_predictions.npy      # out-of-fold predictions (numpy array, shape: n_train)
├── submission.csv           # ready to upload — headerless, (sample_number, prediction)
└── run.log                  # full execution log with timestamps
```

`submission.csv` matches the SIGNATE submission format exactly (headerless, two columns).

## The Data

- **Encoding**: Shift-JIS (Japanese column headers)
- **Features**: 1,555 spectral absorbance values at wavenumbers from 9993.8 to 3999.8 cm-1
- **Target**: moisture content (%), ranging from ~1% to ~299%
- **Train**: 1,322 samples across 13 wood species
- **Test**: 550 samples across 6 completely different species

Neighboring spectral features are correlated at r > 0.999, making the effective dimensionality much lower than 1,555. This is why PLS (which extracts latent variables) and PCA work well here.

## Available Components

### Preprocessors

| Name | Config key | Stateful | Description |
|------|-----------|----------|-------------|
| Standard Normal Variate | `snv` | No | Z-scores each spectrum row-wise. Removes additive baseline shifts. |
| Multiplicative Scatter Correction | `msc` | Yes | Corrects for additive and multiplicative scattering using a reference spectrum learned from training data. |
| Savitzky-Golay Filter | `savgol` | No | Smoothing or derivative filter. 1st derivative removes baseline + sharpens peaks. Params: `window_length`, `polyorder`, `deriv`. |

### Reducers

| Name | Config key | Description |
|------|-----------|-------------|
| PCA | `pca` | Principal Component Analysis. Param: `n_components`. |
| None | `none` | Passthrough. Use when the model handles high-dim input natively (e.g. PLS). |

### Models

| Name | Config key | Description |
|------|-----------|-------------|
| PLS Regression | `pls` | Partial Least Squares. Extracts latent variables correlated with the target. Params: `n_components`, `max_iter`. |

## Dependencies

Managed with [uv](https://docs.astral.sh/uv/). Core dependencies:

- numpy, pandas — data handling
- scipy — Savitzky-Golay filter
- scikit-learn — PCA, PLS, cross-validation, metrics
- pyyaml — config files
- xgboost — available for future model implementations
