# Modeling Segregation Phenomena Using Multifractal Lognormal Cascade

Python implementation of correlated bivariate multifractal lognormal cascades, used to model spatial segregation between two populations.

This repository is the companion code for the article:

> Semecurbe, F. (2026). *Modeling Segregation Phenomena Using Multifractal Log Normal Cascade* (Version 1) [Preprint]. Zenodo. https://doi.org/10.5281/zenodo.25093065

Zenodo record: https://zenodo.org/records/25093065

## Usage

Put `lognormal_cascade.py` in your working directory, then:

```python
import numpy as np
from lognormal_cascade import multivariate_lognormal_cascade

lnc = multivariate_lognormal_cascade(
    7, sigma1=.3, sigma2=.4, corr=.6, rng=np.random.default_rng(0)
)
pi1, pi2 = lnc[..., 0], lnc[..., 1]   # two 256 x 256 fields, each summing to 1
```

### Parameters

| Parameter | Description |
|-----------|-------------|
| `n` | Number of refinement steps; the output grids have side `2**(n+1)` |
| `sigma1`, `sigma2` | Standard deviation of the log-weights of `pi1` and `pi2` (higher = more intermittent) |
| `corr` | Correlation between the log-weights of `pi1` and `pi2`, from -1 to 1 |
| `rng` | Optional `numpy.random.Generator`, for reproducible results |

## Requirements

- Python 3
- NumPy

## Citation

If you use this code, please cite the article:

```bibtex
@misc{semecurbe2026segregation,
  author    = {Semecurbe, François},
  title     = {Modeling Segregation Phenomena Using Multifractal Log Normal Cascade},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25093065},
  url       = {https://zenodo.org/records/25093065}
}
```
