from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

Array = np.ndarray
Objective = Callable[[Array], object]

DEFAULT_DIMS = (10, 50, 100, 200)
DEFAULT_FIDS = "1-128"
DEFAULT_IID = 1
DEFAULT_RUNS = 10
DEFAULT_INSTANCE_SEED = 3849
DEFAULT_ROTATION_MODE = "auto"
DEFAULT_AUTO_ROTATION_THRESHOLD = 64
DEFAULT_ROTATION_BLOCK_SIZE = 64
DEFAULT_POP_SIZE = 100
DEFAULT_MAX_FES = 10_000
DEFAULT_BASE_SEED = 20260819

DEFAULT_OFFSPRING_MULTIPLIER = 10
DEFAULT_GP_TRAIN_MULTIPLIER = 3
DEFAULT_LOGEI_XI = 0.0

DEFAULT_CROSSOVER_PROB = 0.9
DEFAULT_SBX_ETA = 15.0
DEFAULT_MUTATION_ETA = 20.0
DEFAULT_TOURNAMENT_SIZE = 2

DEFAULT_GP_LENGTH_SCALE = 0.20
DEFAULT_GP_BASE_JITTER = 1e-10
DEFAULT_GP_DEDUP_DECIMALS = 12
DEFAULT_OPTIMIZE_GP_HYPERPARAMS = False

GP_LENGTH_SCALE_GRID = (0.03, 0.05, 0.10, 0.20, 0.40, 0.80, 1.60)


def _as_bound_array(value, dim: int) -> Array:
    if np.isscalar(value):
        arr = np.full(dim, float(value), dtype=np.float64)
    else:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if arr.size != dim:
            raise ValueError(f"bound size {arr.size} != dim {dim}")
        arr = arr.copy()
    if not np.all(np.isfinite(arr)):
        raise ValueError("bounds contain NaN/Inf")
    return arr


def _to_numpy_1d(value) -> Array:

    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=np.float64).reshape(-1)


def repair_points(x: Array, lb: Array, ub: Array) -> Array:

    a = np.asarray(x, dtype=np.float64).copy()
    midpoint = 0.5 * (lb + ub)
    if a.ndim == 1:
        a = a.reshape(1, -1)

    a = np.where(np.isnan(a), midpoint[None, :], a)
    a = np.where(np.isposinf(a), ub[None, :], a)
    a = np.where(np.isneginf(a), lb[None, :], a)
    return np.clip(a, lb, ub)


def normalize_x(x: Array, lb: Array, ub: Array) -> Array:
    x = repair_points(x, lb, ub)
    span = ub - lb
    if np.any(~np.isfinite(span)) or np.any(span <= 0):
        raise ValueError("invalid bounds for normalization")
    return np.clip((x - lb) / span, 0.0, 1.0)


def _safe_finite_float(v) -> float:
    try:
        v = float(v)
    except Exception:
        return math.inf
    return v if np.isfinite(v) else math.inf


@dataclass
class EvalCounter:
    func: Objective
    max_fes: int
    fes: int = 0
    best_f: float = math.inf
    best_x: Optional[Array] = None

    @property
    def remaining(self) -> int:
        return max(0, int(self.max_fes - self.fes))

    def many(self, x: Array) -> Array:
        points = np.asarray(x, dtype=np.float64)
        if points.ndim != 2:
            raise ValueError(f"expected 2-D population, got {points.shape}")
        n = min(len(points), self.remaining)
        if n <= 0:
            return np.empty((0,), dtype=np.float64)
        batch = points[:n]

        values = None
        try:
            raw = self.func(batch)
            tmp = _to_numpy_1d(raw)
            if tmp.size == n:
                values = tmp
        except Exception:
            values = None

        if values is None:
            vals = []
            for p in batch:
                try:
                    raw = self.func(p)
                    arr = _to_numpy_1d(raw)
                    vals.append(float(arr[0]) if arr.size else math.inf)
                except Exception:
                    vals.append(math.inf)
            values = np.asarray(vals, dtype=np.float64)

        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if values.size != n:
            raise RuntimeError(f"objective returned {values.size} values for {n} points")
        values = np.where(np.isfinite(values), values, math.inf)

        self.fes += n
        finite = np.isfinite(values)
        if np.any(finite):
            finite_idx = np.where(finite)[0]
            j_local = int(np.argmin(values[finite]))
            j = int(finite_idx[j_local])
            if float(values[j]) < self.best_f:
                self.best_f = float(values[j])
                self.best_x = batch[j].copy()
        return values


def save_history_extreme_compression(history, lb, ub, filepath):
    if not history:
        raise ValueError("history 为空")
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    n_gen = len(history)
    n_pop = int(np.asarray(history[0][0]).shape[0])
    n_dim = int(np.asarray(history[0][0]).shape[1])

    all_pops = np.zeros((n_gen, n_pop, n_dim), dtype=np.float16)
    all_fits = np.zeros((n_gen, n_pop), dtype=np.float16)
    span = ub - lb

    for g, (pop, fit) in enumerate(history):
        pop = np.asarray(pop, dtype=np.float64)
        fit = np.asarray(fit, dtype=np.float64).reshape(-1)
        if pop.shape != (n_pop, n_dim) or fit.size != n_pop:
            raise ValueError(f"history[{g}] shape mismatch: {pop.shape}, {fit.shape}")
        pop = repair_points(pop, lb, ub)
        p01 = np.clip((pop - lb) / span, 0.0, 1.0)
        all_pops[g] = p01.astype(np.float16)

        with np.errstate(over="ignore", invalid="ignore"):
            all_fits[g] = fit.astype(np.float16)

    diff = np.zeros_like(all_pops)
    diff[0] = all_pops[0]
    if n_gen > 1:
        diff[1:] = all_pops[1:] - all_pops[:-1]

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        filepath,
        populations_diff=diff,
        fitnesses=all_fits,
        lb=lb.astype(np.float32),
        ub=ub.astype(np.float32),
        n_generations=n_gen,
        n_pop=n_pop,
        n_dim=n_dim,
    )
    print(f"✅ saved: {filepath}")


def tournament_select(fitness: Array, rng: np.random.Generator, k: int = 2) -> int:
    fit = np.asarray(fitness, dtype=np.float64).reshape(-1)
    safe = np.where(np.isfinite(fit), fit, math.inf)
    idx = rng.integers(0, len(safe), size=max(1, int(k)))
    return int(idx[np.argmin(safe[idx])])


def sbx_pair(p1, p2, lb, ub, rng, eta=15.0, prob=0.9):
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    c1, c2 = p1.copy(), p2.copy()
    if rng.random() > prob:
        return c1, c2
    eps = 1e-14
    for j in range(p1.size):
        if rng.random() > 0.5 or abs(p1[j] - p2[j]) <= eps:
            continue
        x1, x2 = min(p1[j], p2[j]), max(p1[j], p2[j])
        lo, hi = lb[j], ub[j]
        rand = rng.random()
        beta = 1 + 2 * (x1 - lo) / max(x2 - x1, eps)
        alpha = 2 - beta ** (-(eta + 1))
        bq = (
            (rand * alpha) ** (1 / (eta + 1))
            if rand <= 1 / alpha
            else (1 / (2 - rand * alpha)) ** (1 / (eta + 1))
        )
        ch1 = 0.5 * ((x1 + x2) - bq * (x2 - x1))
        beta = 1 + 2 * (hi - x2) / max(x2 - x1, eps)
        alpha = 2 - beta ** (-(eta + 1))
        bq = (
            (rand * alpha) ** (1 / (eta + 1))
            if rand <= 1 / alpha
            else (1 / (2 - rand * alpha)) ** (1 / (eta + 1))
        )
        ch2 = 0.5 * ((x1 + x2) + bq * (x2 - x1))
        ch1, ch2 = np.clip(ch1, lo, hi), np.clip(ch2, lo, hi)
        if rng.random() <= 0.5:
            c1[j], c2[j] = ch2, ch1
        else:
            c1[j], c2[j] = ch1, ch2
    return c1, c2


def polynomial_mutation(x, lb, ub, rng, eta=20.0, prob=None):
    y = np.asarray(x, dtype=np.float64).copy()
    d = y.size
    pm = 1.0 / d if prob is None else float(prob)
    for j in range(d):
        if rng.random() > pm:
            continue
        lo, hi = lb[j], ub[j]
        value = float(np.clip(y[j], lo, hi))
        if hi <= lo:
            continue
        delta1 = (value - lo) / (hi - lo)
        delta2 = (hi - value) / (hi - lo)
        r = rng.random()
        mut_pow = 1.0 / (eta + 1.0)
        if r <= 0.5:
            xy = 1 - delta1
            val = 2 * r + (1 - 2 * r) * (xy ** (eta + 1))
            dq = val**mut_pow - 1
        else:
            xy = 1 - delta2
            val = 2 * (1 - r) + 2 * (r - 0.5) * (xy ** (eta + 1))
            dq = 1 - val**mut_pow
        y[j] = np.clip(value + dq * (hi - lo), lo, hi)
    return y


def generate_ga_offspring(
    parent, fit, n_offspring, lb, ub, rng, crossover_prob, sbx_eta, mutation_eta, tournament_size
):
    children = []
    while len(children) < n_offspring:
        i1 = tournament_select(fit, rng, tournament_size)
        i2 = tournament_select(fit, rng, tournament_size)
        c1, c2 = sbx_pair(parent[i1], parent[i2], lb, ub, rng, sbx_eta, crossover_prob)
        c1 = polynomial_mutation(c1, lb, ub, rng, mutation_eta, 1.0 / parent.shape[1])
        c2 = polynomial_mutation(c2, lb, ub, rng, mutation_eta, 1.0 / parent.shape[1])
        children.append(c1)
        if len(children) < n_offspring:
            children.append(c2)
    return repair_points(np.asarray(children, dtype=np.float64), lb, ub)


def _pairwise_sqdist(x: Array, y: Array) -> Array:

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x2 = np.sum(x * x, axis=1)[:, None]
    y2 = np.sum(y * y, axis=1)[None, :]
    d2 = x2 + y2 - 2.0 * (x @ y.T)
    return np.maximum(d2, 0.0)


def matern52_kernel(x: Array, y: Array, length_scale: float) -> Array:
    ell = max(float(length_scale), 1e-12)
    r = np.sqrt(_pairwise_sqdist(x, y)) / ell
    s5r = math.sqrt(5.0) * r
    return (1.0 + s5r + (5.0 / 3.0) * r * r) * np.exp(-s5r)


def robust_y_transform(y: Array):

    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(y)):
        raise ValueError("robust_y_transform requires finite y")
    magnitude = max(1.0, float(np.max(np.abs(y))))
    y0 = y / magnitude
    center = float(np.median(y0))
    q25, q75 = np.percentile(y0, [25.0, 75.0])
    iqr = float(q75 - q25)
    std = float(np.std(y0))
    scale = max(iqr, std, 1e-12)
    z = (y0 - center) / scale
    return z, magnitude, center, scale


class RobustMaternGP:
    def __init__(self, length_scale=0.20, base_jitter=1e-10, optimize=False):
        self.length_scale = float(length_scale)
        self.base_jitter = max(float(base_jitter), 1e-14)
        self.optimize = bool(optimize)
        self.fitted = False

    def _nll(self, x, yz, ell, jitter):
        K = matern52_kernel(x, x, ell)
        K.flat[:: K.shape[0] + 1] += jitter
        L = np.linalg.cholesky(K)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, yz))
        return (
            0.5 * float(yz @ alpha)
            + float(np.sum(np.log(np.diag(L))))
            + 0.5 * len(yz) * math.log(2 * math.pi)
        )

    def fit(self, x_unit: Array, y: Array):
        x = np.asarray(x_unit, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if x.ndim != 2 or x.shape[0] != y.size or y.size < 2:
            raise ValueError("GP needs >=2 aligned samples")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("GP train data contains NaN/Inf")

        yz, self.y_magnitude, self.y_center, self.y_scale = robust_y_transform(y)

        jitters = sorted(
            set(
                [
                    self.base_jitter,
                    1e-12,
                    1e-11,
                    1e-10,
                    1e-9,
                    1e-8,
                    1e-7,
                    1e-6,
                    1e-5,
                    1e-4,
                    1e-3,
                    1e-2,
                ]
            )
        )
        ell_candidates = GP_LENGTH_SCALE_GRID if self.optimize else (self.length_scale,)

        best = None
        last_error = None
        for jitter in jitters:
            for ell in ell_candidates:
                try:
                    K = matern52_kernel(x, x, ell)
                    K.flat[:: K.shape[0] + 1] += jitter
                    L = np.linalg.cholesky(K)
                    alpha = np.linalg.solve(L.T, np.linalg.solve(L, yz))
                    if not np.all(np.isfinite(alpha)):
                        raise FloatingPointError("nonfinite GP alpha")
                    nll = (
                        0.5 * float(yz @ alpha)
                        + float(np.sum(np.log(np.diag(L))))
                        + 0.5 * len(yz) * math.log(2 * math.pi)
                    )
                    if np.isfinite(nll) and (best is None or nll < best[0]):
                        best = (nll, float(ell), float(jitter), L, alpha)
                except (np.linalg.LinAlgError, FloatingPointError, ValueError, OverflowError) as e:
                    last_error = e
            if best is not None and not self.optimize:
                break

        if best is None:
            raise RuntimeError(f"GP Cholesky failed after jitter retries: {last_error}")

        _, self.length_scale_, self.jitter_, self.L_, self.alpha_ = best
        self.x_train_ = x.copy()
        self.fitted = True
        return self

    def transform_y(self, y):
        y = np.asarray(y, dtype=np.float64)
        return ((y / self.y_magnitude) - self.y_center) / self.y_scale

    def predict_scaled(self, x_unit: Array):
        if not self.fitted:
            raise RuntimeError("GP not fitted")
        xs = np.asarray(x_unit, dtype=np.float64)
        Kxs = matern52_kernel(xs, self.x_train_, self.length_scale_)
        mu = Kxs @ self.alpha_
        v = np.linalg.solve(self.L_, Kxs.T)

        var = 1.0 - np.sum(v * v, axis=0)
        var = np.maximum(var, 1e-16)
        std = np.sqrt(var)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        std = np.where(np.isfinite(std), std, 1.0)
        return mu, std


def choose_gp_training_subset(db_x, db_y, max_points, lb, ub, dedup_decimals=12):
    x = np.asarray(db_x, dtype=np.float64)
    y = np.asarray(db_y, dtype=np.float64).reshape(-1)
    if x.ndim != 2 or x.shape[0] != y.size:
        raise ValueError("database shape mismatch")

    finite = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    x, y = x[finite], y[finite]
    if len(y) == 0:
        return np.empty((0, db_x.shape[1])), np.empty((0,))

    order = np.argsort(y, kind="stable")
    x, y = x[order], y[order]

    xu = normalize_x(x, lb, ub)
    keep = []
    seen = set()
    decimals = int(dedup_decimals)
    for i, row in enumerate(xu):
        key = np.round(row, decimals=decimals).tobytes()
        if key not in seen:
            seen.add(key)
            keep.append(i)
            if len(keep) >= int(max_points):
                break
    keep = np.asarray(keep, dtype=int)
    return x[keep], y[keep]


def _normal_cdf(z: Array) -> Array:

    z = np.asarray(z, dtype=np.float64)
    a = np.abs(z)
    t = 1.0 / (1.0 + 0.2316419 * a)
    poly = t * (
        0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))
    )
    phi = np.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi)
    cdf_pos = 1.0 - phi * poly
    return np.where(z >= 0, cdf_pos, 1.0 - cdf_pos)


def log_expected_improvement(gp: RobustMaternGP, x, lb, ub, best_y, xi=0.0):
    xu = normalize_x(x, lb, ub)
    mu, std = gp.predict_scaled(xu)
    best_scaled = float(gp.transform_y(np.asarray([best_y]))[0])

    improvement = best_scaled - mu - float(xi)
    std = np.maximum(std, 1e-15)
    z = improvement / std

    out = np.empty_like(z)
    tail = z < -8.0
    regular = ~tail

    if np.any(regular):
        zr = z[regular]
        phi = np.exp(-0.5 * zr * zr) / math.sqrt(2.0 * math.pi)
        cdf = _normal_cdf(zr)
        ei = improvement[regular] * cdf + std[regular] * phi
        out[regular] = np.log(np.maximum(ei, np.finfo(np.float64).tiny))

    if np.any(tail):
        a = -z[tail]
        corr = 1.0 - 3.0 / (a * a) + 15.0 / (a**4)
        corr = np.maximum(corr, 1e-12)
        log_phi = -0.5 * a * a - 0.5 * math.log(2.0 * math.pi)
        out[tail] = np.log(std[tail]) + log_phi - 2.0 * np.log(a) + np.log(corr)

    out = np.where(np.isfinite(out), out, -1e300)
    return out


def novelty_scores(candidates, db_x, lb, ub):

    c = normalize_x(candidates, lb, ub)
    d = normalize_x(db_x, lb, ub)
    if len(d) == 0:
        return np.ones(len(c), dtype=np.float64)

    scores = np.empty(len(c), dtype=np.float64)
    chunk = 512
    for i in range(0, len(c), chunk):
        part = c[i : i + chunk]
        d2 = _pairwise_sqdist(part, d)
        scores[i : i + chunk] = np.sqrt(np.min(d2, axis=1))
    return scores


def point_cache_key(x: Array) -> bytes:
    return np.ascontiguousarray(np.asarray(x, dtype=np.float64)).tobytes()


def build_cache(x, y):
    cache = {}
    for row, val in zip(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)):
        k = point_cache_key(row)
        v = _safe_finite_float(val)
        if k not in cache or v < cache[k]:
            cache[k] = v
    return cache


def select_top_n_with_cache_budget(candidates, scores, cache, n_select, remaining_fes):
    candidates = np.asarray(candidates, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    scores = np.where(np.isfinite(scores), scores, -1e300)
    order = np.argsort(-scores, kind="stable")

    rows, keys, selected_scores = [], [], []
    planned = {}
    new_order = []
    for idx in order:
        row = candidates[int(idx)]
        key = point_cache_key(row)
        if key in cache or key in planned:
            pass
        elif len(planned) < int(remaining_fes):
            planned[key] = row.copy()
            new_order.append(key)
        else:
            continue
        rows.append(row.copy())
        keys.append(key)
        selected_scores.append(float(scores[int(idx)]))
        if len(rows) == int(n_select):
            break

    if len(rows) != int(n_select):
        raise RuntimeError(f"cannot form {n_select} cached/evaluable parents")
    new_points = (
        np.vstack([planned[k] for k in new_order])
        if new_order
        else np.empty((0, candidates.shape[1]))
    )
    return np.asarray(rows), keys, new_points, new_order, np.asarray(selected_scores)


class GPLogEIGAEA:
    name = "GP-LogEI-GA-Direct"

    def __init__(
        self,
        dim,
        lb,
        ub,
        pop_size=100,
        max_fes=10000,
        seed=0,
        offspring_multiplier=10,
        gp_train_multiplier=3,
        logei_xi=0.0,
        crossover_prob=0.9,
        sbx_eta=15.0,
        mutation_eta=20.0,
        tournament_size=2,
        gp_length_scale=0.20,
        gp_base_jitter=1e-10,
        gp_dedup_decimals=12,
        optimize_gp_hyperparams=False,
    ):
        self.dim = int(dim)
        self.lb = _as_bound_array(lb, self.dim)
        self.ub = _as_bound_array(ub, self.dim)
        if np.any(self.ub <= self.lb):
            raise ValueError("invalid bounds")
        self.pop_size = int(pop_size)
        self.max_fes = int(max_fes)
        self.rng = np.random.default_rng(int(seed))
        self.seed = int(seed)
        self.offspring_multiplier = int(offspring_multiplier)
        self.gp_train_multiplier = int(gp_train_multiplier)
        self.logei_xi = float(logei_xi)
        self.crossover_prob = float(crossover_prob)
        self.sbx_eta = float(sbx_eta)
        self.mutation_eta = float(mutation_eta)
        self.tournament_size = int(tournament_size)
        self.gp_length_scale = float(gp_length_scale)
        self.gp_base_jitter = float(gp_base_jitter)
        self.gp_dedup_decimals = int(gp_dedup_decimals)
        self.optimize_gp_hyperparams = bool(optimize_gp_hyperparams)
        if self.pop_size < 2 or self.max_fes < self.pop_size:
            raise ValueError("require pop_size>=2 and max_fes>=pop_size")

    def optimize(self, func: Objective, verbose=False, store_history=True):
        ev = EvalCounter(func, self.max_fes)
        n = self.pop_size

        u = (np.arange(n)[:, None] + self.rng.random((n, self.dim))) / n
        for j in range(self.dim):
            self.rng.shuffle(u[:, j])
        parent = self.lb + u * (self.ub - self.lb)
        parent = repair_points(parent, self.lb, self.ub)
        parent_fit = ev.many(parent)

        db_x = parent.copy()
        db_y = parent_fit.copy()
        cache = build_cache(db_x, db_y)
        history = [(parent.copy(), parent_fit.copy())] if store_history else []
        history_fes = [int(ev.fes)] if store_history else []

        generation = 0
        while ev.remaining > 0:
            generation += 1
            train_x, train_y = choose_gp_training_subset(
                db_x,
                db_y,
                self.gp_train_multiplier * n,
                self.lb,
                self.ub,
                self.gp_dedup_decimals,
            )

            gp = None
            acquisition_name = "NoveltyFallback"
            gp_jitter = math.nan
            gp_ell = math.nan
            if len(train_y) >= 2:
                try:
                    gp = RobustMaternGP(
                        length_scale=self.gp_length_scale,
                        base_jitter=self.gp_base_jitter,
                        optimize=self.optimize_gp_hyperparams,
                    ).fit(normalize_x(train_x, self.lb, self.ub), train_y)
                    acquisition_name = "LogEI"
                    gp_jitter = gp.jitter_
                    gp_ell = gp.length_scale_
                except Exception as e:
                    if verbose:
                        print(
                            f"[{self.name}] GP fallback at gen={generation}: {type(e).__name__}: {e}"
                        )

            offspring = generate_ga_offspring(
                parent,
                parent_fit,
                self.offspring_multiplier * n,
                self.lb,
                self.ub,
                self.rng,
                self.crossover_prob,
                self.sbx_eta,
                self.mutation_eta,
                self.tournament_size,
            )
            candidates = repair_points(np.vstack([offspring, parent]), self.lb, self.ub)

            finite_db_y = db_y[np.isfinite(db_y)]
            if gp is not None and len(finite_db_y):
                scores = log_expected_improvement(
                    gp,
                    candidates,
                    self.lb,
                    self.ub,
                    best_y=float(np.min(finite_db_y)),
                    xi=self.logei_xi,
                )
            else:
                scores = novelty_scores(
                    candidates, db_x[np.all(np.isfinite(db_x), axis=1)], self.lb, self.ub
                )

            selected, selected_keys, new_points, new_keys, selected_scores = (
                select_top_n_with_cache_budget(candidates, scores, cache, n, ev.remaining)
            )
            n_new = len(new_keys)
            if n_new == 0:
                if verbose:
                    print(f"[{self.name}] all selected points cached; stop to avoid infinite loop")
                break

            new_fit = ev.many(new_points)
            for k, val in zip(new_keys, new_fit):
                cache[k] = _safe_finite_float(val)
            db_x = np.vstack([db_x, new_points])
            db_y = np.concatenate([db_y, new_fit])

            parent = selected
            parent_fit = np.asarray([cache[k] for k in selected_keys], dtype=np.float64)
            if store_history:
                history.append((parent.copy(), parent_fit.copy()))
                history_fes.append(int(ev.fes))

            if verbose:
                print(
                    f"[{self.name}] gen={generation:03d} FEs={ev.fes:5d}/{self.max_fes} "
                    f"new={n_new:3d} cache={n - n_new:3d} DB={len(db_y):5d} "
                    f"GP={len(train_y):3d} acq={acquisition_name} "
                    f"ell={gp_ell:.3g} jitter={gp_jitter:.1e} best={ev.best_f:.8e}"
                )

        self.fes = ev.fes
        self.best_f = ev.best_f
        self.best_x = None if ev.best_x is None else ev.best_x.copy()
        self.pop = parent.copy()
        self.fitness = parent_fit.copy()
        self.database_x = db_x
        self.database_y = db_y
        self.true_eval_cache = cache
        self.history_fes = np.asarray(history_fes, dtype=np.int64)
        return history, self.lb.copy(), self.ub.copy()


try:
    pass
except Exception as e:
    raise ImportError(
        "无法导入同目录下的 designx_ioh。请确认 data/designx_ioh/ 包含 "
        "basic_problem.py、benchmark.py、problem.py 等文件。"
    ) from e
