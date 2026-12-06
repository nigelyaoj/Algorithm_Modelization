from __future__ import annotations

import numpy as np


def standardized_target(values: np.ndarray) -> np.ndarray:
    raw = np.asarray(values, dtype=np.float64)
    scale = float(raw.std(ddof=1)) if raw.size > 1 else 0.0
    return ((raw - float(raw.mean())) / max(scale, 1.0e-8)).astype(np.float64)


def _rbf_scores(
    archive_x: np.ndarray,
    target_z: np.ndarray,
    candidates: np.ndarray,
    *,
    smoothing: float,
    neighbors: int,
) -> np.ndarray:
    from scipy.interpolate import RBFInterpolator

    model = RBFInterpolator(
        np.asarray(archive_x, dtype=np.float64),
        np.asarray(target_z, dtype=np.float64),
        neighbors=min(int(neighbors), len(archive_x)),
        smoothing=float(smoothing),
        kernel="thin_plate_spline",
        degree=-1,
    )
    return np.asarray(model(np.asarray(candidates, dtype=np.float64)), dtype=np.float64)


def generate_rbf_mixup_augmentation(
    archive_x: np.ndarray,
    archive_y: np.ndarray,
    *,
    size: int,
    seed: int,
    mixup_neighbors: int = 10,
    smoothing: float = 1.0e-2,
    rbf_neighbors: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(archive_x, dtype=np.float32)
    y = np.asarray(archive_y, dtype=np.float64)
    order = np.argsort(y, kind="stable")[: min(100, y.size)]
    support = x[order]
    squared_distance = np.square(
        support[:, None, :].astype(np.float64) - support[None, :, :].astype(np.float64)
    ).sum(axis=-1)
    np.fill_diagonal(squared_distance, np.inf)
    neighbor_count = min(int(mixup_neighbors), support.shape[0] - 1)
    nearest = np.argsort(squared_distance, axis=1, kind="stable")[:, :neighbor_count]
    generator = np.random.default_rng(seed)
    base_indices = generator.integers(0, support.shape[0], size=size)
    neighbor_slots = generator.integers(0, neighbor_count, size=size)
    paired_indices = nearest[base_indices, neighbor_slots]
    mix = generator.uniform(0.2, 0.8, size=(size, 1)).astype(np.float32)
    pseudo_x = (mix * support[base_indices] + (1.0 - mix) * support[paired_indices]).astype(
        np.float32
    )
    pseudo_z = _rbf_scores(
        x,
        standardized_target(y),
        pseudo_x,
        smoothing=smoothing,
        neighbors=rbf_neighbors,
    ).astype(np.float32)
    if not np.isfinite(pseudo_x).all() or not np.isfinite(pseudo_z).all():
        raise FloatingPointError("A2M_eop RBF augmentation returned NaN/Inf")
    return pseudo_x, pseudo_z


def select_batch_indices(
    *,
    eligible: np.ndarray,
    scores: np.ndarray,
    candidates: np.ndarray,
    archive_x: np.ndarray,
    size: int = 5,
    diverse_top_k: int = 30,
) -> np.ndarray:
    allowed = np.asarray(eligible, dtype=np.int64)
    values = np.asarray(scores, dtype=np.float64)
    query = np.asarray(candidates, dtype=np.float32)
    if allowed.size < size or size != 5:
        raise ValueError("A2M_eop requires at least five eligible candidates")
    ordered = allowed[np.argsort(values[allowed], kind="stable")]
    chosen = ordered[:3].tolist()
    candidate_subset = ordered[: min(max(diverse_top_k, size), ordered.size)]
    archive = np.asarray(archive_x, dtype=np.float32)
    for _ in range(2):
        remaining = np.asarray(
            [index for index in candidate_subset if int(index) not in chosen],
            dtype=np.int64,
        )
        if remaining.size == 0:
            remaining = np.asarray(
                [index for index in ordered if int(index) not in chosen],
                dtype=np.int64,
            )
        references = np.concatenate((archive, query[np.asarray(chosen)]), axis=0)
        distances = np.linalg.norm(query[remaining, None, :] - references[None, :, :], axis=-1).min(
            axis=1
        )
        chosen.append(int(remaining[int(np.argmax(distances))]))
    return np.asarray(chosen, dtype=np.int64)
