"""Causal cross-sectional orthogonalization against sector, beta, and idiosyncratic volatility."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from market_predictor.features.technical.predictors import centered_rank

FloatArray = npt.NDArray[np.float64]
Float32Array = npt.NDArray[np.float32]
BoolArray = npt.NDArray[np.bool_]


def cross_sectional_neutralize(
    values: FloatArray,
    eligible: BoolArray,
    sector: npt.NDArray[np.int16],
    beta_signed_rank: Float32Array | FloatArray,
    idio_vol_signed_rank: Float32Array | FloatArray,
    *,
    rerank: bool = True,
    min_stocks: int = 20,
) -> FloatArray:
    """Project ``values[t]`` orthogonal to ``[1, sector_dummies[t], beta_rank[t], idio_vol_rank[t]]`` per session.

    Uses only cross-sectional quantities at row ``t`` (strictly ``<= t``, zero cross-date leakage).
    When ``rerank=False``, the returned residuals have exact 0.0 mean within every populated sector and
    exact 0.0 dot product with ``beta_signed_rank[t]`` and ``idio_vol_signed_rank[t]`` on ``eligible & finite(values)``.
    When ``rerank=True``, those residuals are mapped to centered cross-sectional ranks in ``[-0.5, +0.5]``.
    """
    n_sess, n_sec = values.shape
    out = np.full((n_sess, n_sec), np.nan, dtype=np.float64)
    beta_f = np.asarray(beta_signed_rank, dtype=np.float64)
    ivol_f = np.asarray(idio_vol_signed_rank, dtype=np.float64)

    for r in range(n_sess):
        mask = eligible[r] & np.isfinite(values[r])
        n = int(mask.sum())
        if n < min_stocks:
            continue
        y = values[r, mask].astype(np.float64)
        sec_r = sector[r, mask]
        uniq_s = [int(s) for s in np.unique(sec_r) if int(s) >= 0]

        cols: list[FloatArray] = [np.ones(n, dtype=np.float64)]
        for s_code in uniq_s:
            cols.append((sec_r == s_code).astype(np.float64))
        b_vec = np.where(np.isfinite(beta_f[r, mask]), beta_f[r, mask], 0.0)
        v_vec = np.where(np.isfinite(ivol_f[r, mask]), ivol_f[r, mask], 0.0)
        cols.append(b_vec)
        cols.append(v_vec)

        x_mat = np.column_stack(cols)
        xtx = x_mat.T @ x_mat
        xtx.flat[:: xtx.shape[0] + 1] += 1e-9
        coef = np.linalg.solve(xtx, x_mat.T @ y)
        resid = y - x_mat @ coef
        out[r, mask] = resid

    if rerank:
        return centered_rank(out, eligible)
    return out


__all__ = ["cross_sectional_neutralize"]
