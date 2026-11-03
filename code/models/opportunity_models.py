"""
TASK 3 - Intervening-opportunity class models: Universal Opportunity (UO) and
the classical Radiation model.

================================ FORMULAE ===================================
Source: Er-Jian Liu & Xiao-Yong Yan, "A universal opportunity model for human
mobility", Scientific Reports 10, 4657 (2020).
Preprint used for the equations: arXiv:2001.03701v1 (11 Jan 2020), Section II.A.

UO model, Eq. (4):

                        (m_i + alpha*s_ij) * m_j
    P_ij  ~  -------------------------------------------------------------
             [m_i + (alpha+beta)*s_ij] * [m_i + (alpha+beta)*s_ij + m_j]

    with  alpha >= 0, beta >= 0, alpha + beta <= 1.

UO model, Eq. (5) - production constrained:

    T_ij = O_i * P_ij ,   P_ij = (above) / sum_j (above)

    m_i   number of opportunities at origin i      (here: population of i)
    m_j   number of opportunities at destination j (here: population of j)
    s_ij  intervening opportunities: the total number of opportunities at all
          locations k whose distance from i is shorter than the distance from
          i to j, excluding i and j  (Stouffer 1940; ref. [30] in the paper)
    O_i   total outflow from i

Special cases derived in the paper (Eqs. 6-8):
    alpha=0, beta=0  -> Opportunity Only (OO):  P_ij ~ m_j / (m_i + m_j)
    alpha=1, beta=0  -> Opportunity Priority Selection (OPS):
                        P_ij ~ m_j / (m_i + s_ij + m_j)
    alpha=0, beta=1  -> RADIATION MODEL (Simini et al. 2012, ref. [32]):
                        P_ij ~ m_i*m_j / [(m_i + s_ij)(m_i + s_ij + m_j)]

The radiation model is therefore nested inside the UO model; this module
implements it both in its own closed form and as UO(0, 1) so the two can be
checked against each other.

Soerensen similarity index, Eq. (10) of the same paper:

    SSI = 1/(N(N-1)) * sum_i sum_{j!=i} 2*min(T_ij, T'_ij) / (T_ij + T'_ij)

    T_ij predicted flux, T'_ij empirical flux, N number of locations.
    NOTE: the paper averages over the complete N(N-1) matrix. Here only the
    validation rows of a fold carry an empirical flux, so the average is taken
    over those rows. This is reported for comparability with Liu & Yan, it is
    NOT used as a fitting objective.
=============================================================================
"""
import numpy as np

EPS = 1e-6


# ---------------------------------------------------------------- geometry --
def build_matrices(od_pairs, city_features):
    """Return (cities, pop[N], dist[N,N], index_of_city)."""
    cities = sorted(city_features['city'].unique())
    idx = {c: k for k, c in enumerate(cities)}
    n = len(cities)

    pop = np.zeros(n, dtype=float)
    for c, p in zip(city_features['city'], city_features['population']):
        pop[idx[c]] = float(p)

    dist = np.full((n, n), np.nan, dtype=float)
    np.fill_diagonal(dist, 0.0)
    oi = od_pairs['origin_city'].map(idx).values
    di = od_pairs['destination_city'].map(idx).values
    dist[oi, di] = od_pairs['distance_km'].values

    if np.isnan(dist).any():
        raise ValueError("distance matrix incomplete")
    return cities, pop, dist, idx


def compute_sij(dist, pop):
    """
    s_ij = sum of populations of all cities k with d_ik < d_ij, excluding i and j.

    d_ii = 0 < d_ij for every j != i, so i is always inside the circle and is
    subtracted explicitly. j itself is never inside because the comparison is
    strict (d_ij < d_ij is false).
    """
    n = len(pop)
    s = np.zeros((n, n), dtype=float)
    for i in range(n):
        order = np.argsort(dist[i], kind='stable')
        d_sorted = dist[i][order]
        cum = np.cumsum(pop[order])
        # number of k with d_ik strictly smaller than d_ij
        pos = np.searchsorted(d_sorted, dist[i], side='left')
        inner = np.where(pos > 0, cum[np.maximum(pos - 1, 0)], 0.0)
        s[i] = inner - pop[i]          # remove the origin itself
    np.fill_diagonal(s, 0.0)
    return np.maximum(s, 0.0)


# ------------------------------------------------------------------ models --
def _normalise(q):
    """Row-normalise a non-negative kernel, zero diagonal."""
    q = np.array(q, dtype=float, copy=True)
    np.fill_diagonal(q, 0.0)
    rows = q.sum(axis=1, keepdims=True)
    rows[rows <= 0] = 1.0
    return q / rows


def uo_kernel(pop, sij, alpha, beta):
    """Unnormalised Eq. (4) kernel."""
    m_i = pop[:, None]
    m_j = pop[None, :]
    ab = alpha + beta
    num = (m_i + alpha * sij) * m_j
    den = (m_i + ab * sij) * (m_i + ab * sij + m_j)
    return num / den


def uo_probabilities(pop, sij, alpha, beta):
    """UO model P_ij, Eq. (4) + row normalisation of Eq. (5)."""
    if alpha < 0 or beta < 0 or alpha + beta > 1 + 1e-12:
        raise ValueError(f"UO requires alpha,beta >= 0 and alpha+beta <= 1; "
                         f"got alpha={alpha}, beta={beta}")
    return _normalise(uo_kernel(pop, sij, alpha, beta))


def radiation_probabilities(pop, sij):
    """Classical radiation model, Eq. (8) / Simini et al. 2012. Parameter free."""
    m_i = pop[:, None]
    m_j = pop[None, :]
    q = (m_i * m_j) / ((m_i + sij) * (m_i + sij + m_j))
    return _normalise(q)


# ------------------------------------------------------------------ fitting --
def fit_alpha_beta(P_lookup, rows_i, rows_j, y_true, grid):
    """
    Grid search over the simplex {alpha,beta >= 0, alpha+beta <= 1}.

    Objective: minimise the residual variance of log(y) - log(P) on the training
    rows. Because the global scaling constant C is estimated as the mean of that
    residual, profiling C out turns the log-space SSE into n * Var(residual).
    Minimising it is therefore exactly equivalent to maximising the training
    Log-R2 under global scaling - the same log-space least-squares criterion the
    gravity models in this pipeline use.

    P_lookup(alpha, beta) must return the full N x N probability matrix.
    """
    log_y = np.log(y_true + EPS)
    best = None
    for alpha, beta in grid:
        P = P_lookup(alpha, beta)
        p = np.maximum(P[rows_i, rows_j], EPS)
        r = log_y - np.log(p)
        obj = float(np.var(r))
        if best is None or obj < best[0]:
            best = (obj, alpha, beta)
    return best[1], best[2], best[0]


def estimate_scaling(P, rows_i, rows_j, y_true, per_origin=False, n_cities=None):
    """
    Estimate the log scaling constant(s) mapping relative probabilities to flows.

    global     : one log C   = mean(log y - log P) over all training rows.
    per_origin : one log C_i = mean(...) over the training rows of origin i,
                 falling back to the global value for origins with no training
                 row in this fold. log C_i is the estimator of log O_i, i.e. the
                 production-constrained form of Eq. (5).
    """
    log_y = np.log(y_true + EPS)
    log_p = np.log(np.maximum(P[rows_i, rows_j], EPS))
    resid = log_y - log_p
    global_c = float(np.mean(resid))
    if not per_origin:
        return global_c
    c = np.full(n_cities, global_c, dtype=float)
    for i in np.unique(rows_i):
        c[i] = float(np.mean(resid[rows_i == i]))
    return c


def predict(P, rows_i, rows_j, log_c):
    """Map probabilities to flows with a global (scalar) or per-origin log_c."""
    log_p = np.log(np.maximum(P[rows_i, rows_j], EPS))
    c = log_c if np.isscalar(log_c) else np.asarray(log_c)[rows_i]
    return np.exp(c + log_p)


# ------------------------------------------------------------------ metrics --
def calc_log_r2(y_t, y_p):
    """Identical to main_extended's calc_log_r2."""
    log_t = np.log(y_t + EPS)
    log_p = np.log(np.maximum(y_p, EPS))
    ss_res = np.sum((log_t - log_p) ** 2)
    ss_tot = np.sum((log_t - np.mean(log_t)) ** 2)
    return 1 - (ss_res / ss_tot)


def calc_ssi(y_true, y_pred):
    """Soerensen similarity index, Eq. (10), averaged over the supplied pairs."""
    t = np.asarray(y_pred, dtype=float)
    tp = np.asarray(y_true, dtype=float)
    denom = t + tp
    with np.errstate(divide='ignore', invalid='ignore'):
        terms = np.where(denom > 0, 2.0 * np.minimum(t, tp) / denom, 0.0)
    return float(np.mean(terms))


def simplex_grid(step=0.05):
    """All (alpha, beta) with alpha,beta >= 0 and alpha+beta <= 1."""
    k = int(round(1.0 / step))
    return [(a / k, b / k) for a in range(k + 1) for b in range(k + 1 - a)]
