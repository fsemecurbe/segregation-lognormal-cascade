"""
lognormal_cascade.py
====================

Generate 2-D *bivariate* multiplicative lognormal cascades.

A multiplicative cascade starts from a small grid and repeatedly
refines it: each cell is split into 2x2 children, and each child gets
its parent's value multiplied by a random weight. After ``n`` steps the
result is a (2**(n+1)) x (2**(n+1)) field with intermittent, multifractal
structure (rare, very intense hot spots next to large calm areas).

This module builds two cascades, pi1 and pi2, at the same time. At every
cell their weights are drawn together from a bivariate lognormal
distribution, so the two fields can be correlated with each other.

Usage
-----
>>> from lognormal_cascade import multivariate_lognormal_cascade
>>> lnc = multivariate_lognormal_cascade(7, sigma1=.3, sigma2=.4, corr=.6)
>>> lnc.shape
(256, 256, 2)
>>> pi1, pi2 = lnc[..., 0], lnc[..., 1]
"""

import numpy as np

# Module-level random generator, used when the caller does not supply one.
_default_rng = np.random.default_rng()


def multivariate_lognormal_cascade(n, sigma1=1, sigma2=1, corr=0, rng=None):
    """
    Build two correlated 2-D multiplicative lognormal cascades.

    Parameters
    ----------
    n : int
        Number of refinement steps after the initial 2x2 grid.
        The output grids have side length 2**(n + 1)
        (e.g. n=7 gives 256 x 256).
    sigma1 : float, default 1
        Standard deviation of the log-weights of the first field (pi1).
        Larger values make pi1 more intermittent (spikier).
    sigma2 : float, default 1
        Standard deviation of the log-weights of the second field (pi2).
    corr : float, default 0
        Correlation, between -1 and 1, of the log-weights of pi1 and pi2.
        0 gives independent fields, 1 gives fields driven by the same
        random draws (up to the scale set by sigma1 and sigma2).
    rng : numpy.random.Generator, optional
        Random generator to use. Pass ``np.random.default_rng(seed)``
        for reproducible results. If omitted, a module-level generator
        is used.

    Returns
    -------
    numpy.ndarray, shape (2**(n+1), 2**(n+1), 2)
        ``[..., 0]`` is pi1 and ``[..., 1]`` is pi2. Each field is normalised
        so that it sums to 1, so it can be read as a probability
        (or mass) distribution over the grid.
    """
    if rng is None:
        rng = _default_rng

    # --- Parameters of the normal distribution of the log-weights --------
    # A weight W = exp(X) with X ~ N(mu, sigma^2) has E[W] = exp(mu + sigma^2/2).
    # Choosing mu = -sigma^2 / 2 makes E[W] = 1, so the cascade conserves
    # mass on average at every step (the "canonical" cascade condition).
    mu1 = -1 / 2 * sigma1**2
    mu2 = -1 / 2 * sigma2**2
    mean = np.array([mu1, mu2])

    # Covariance matrix of (log W_P, log W_Q):
    #   [ sigma1^2                corr*sigma1*sigma2 ]
    #   [ corr*sigma1*sigma2      sigma2^2           ]
    cov = np.array([
        [sigma1**2,              corr * sigma1 * sigma2],
        [corr * sigma1 * sigma2, sigma2**2],
    ])

    # Note on method="cholesky": with this method the log-weights of pi1 are
    # exactly sigma1 * Z + mu1, where Z are the same standard normal draws
    # whatever sigma1 is. So with a fixed seed, changing sigma1 keeps the
    # same spatial pattern and only changes its contrast, which makes
    # figures for several sigmas directly comparable.

    # --- Step 0: initial 2x2 grid ----------------------------------------
    # Draw 4 pairs of correlated weights, one pair per cell.
    # pi12 has shape (4, 2): column 0 is for pi1, column 1 for pi2.
    pi12 = np.exp(rng.multivariate_normal(mean, cov, 4, method="cholesky"))
    pi1 = pi12[:, 0].reshape(2, 2)
    pi2 = pi12[:, 1].reshape(2, 2)

    # --- Steps 1..n: refine the grid -------------------------------------
    for _ in range(n):
        # The grid doubles in each direction, so it will have
        # (2 * side)^2 = side^2 * 4 cells; draw one weight pair per cell.
        n_cells = pi1.shape[0] ** 2 * 4
        pi12 = np.exp(rng.multivariate_normal(mean, cov, n_cells, method="cholesky"))

        # np.kron with a 2x2 block of ones copies each cell into
        # 2x2 children that all inherit the parent's value...
        pi1 = np.kron(pi1, np.ones((2, 2)))
        pi2 = np.kron(pi2, np.ones((2, 2)))

        # ...then each child is multiplied by its own random weight.
        pi1 = pi1 * pi12[:, 0].reshape(pi1.shape)
        pi2 = pi2 * pi12[:, 1].reshape(pi2.shape)

    # --- Normalise -------------------------------------------------------
    # Rescale each field to sum to 1 (a probability measure on the grid).
    pi1 = pi1 / np.sum(pi1)
    pi2 = pi2 / np.sum(pi2)

    # Stack the two fields along a last axis: shape (side, side, 2).
    return np.stack([pi1, pi2], axis=-1)


if __name__ == "__main__":
    # Quick demo when the file is run directly: python lognormal_cascade.py
    lnc = multivariate_lognormal_cascade(
        7, sigma1=.3, sigma2=.4, corr=.6, rng=np.random.default_rng(0)
    )
    pi1, pi2 = lnc[..., 0], lnc[..., 1]
    print("shape:", lnc.shape)
    print("sums:", pi1.sum(), pi2.sum())
    print("corr(log pi1, log pi2):",
          np.corrcoef(np.log(pi1).ravel(), np.log(pi2).ravel())[0, 1])
