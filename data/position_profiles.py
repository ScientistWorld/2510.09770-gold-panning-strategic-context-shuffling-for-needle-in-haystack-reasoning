"""Position detector profiles for controlled GOLD PANNING experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PositionProfile:
    """Per-position citation rates used by the black-box detector."""

    tpr: np.ndarray
    fpr: np.ndarray

    def clipped(self, eps: float = 1e-4) -> "PositionProfile":
        return PositionProfile(
            tpr=np.clip(self.tpr.astype(float), eps, 1.0 - eps),
            fpr=np.clip(self.fpr.astype(float), eps, 1.0 - eps),
        )

    @property
    def diagnosticity(self) -> np.ndarray:
        return np.abs(self.tpr - self.fpr)


def lost_in_middle_profile(n_positions: int, *, strength: float = 1.0) -> PositionProfile:
    """Create a primacy/recency detector profile like long-context LLM bias."""

    x = np.linspace(0.0, 1.0, n_positions)
    edge = np.maximum(np.exp(-x / 0.12), np.exp(-(1.0 - x) / 0.12))
    edge = (edge - edge.min()) / max(edge.max() - edge.min(), 1e-12)
    # The controlled simulation needs a detectable but noisy citation signal.
    # Edges are substantially more reliable than the middle, matching the
    # primacy/recency bias exploited by GOLD PANNING.
    tpr = 0.22 + strength * (0.68 * edge)
    fpr = 0.015 + strength * (0.04 * (1.0 - edge))
    return PositionProfile(tpr=tpr, fpr=fpr).clipped()


def flat_profile(n_positions: int, *, tpr: float = 0.55, fpr: float = 0.02) -> PositionProfile:
    """Create a homogeneous control profile with no exploitable position ordering."""

    return PositionProfile(
        tpr=np.full(n_positions, tpr, dtype=float),
        fpr=np.full(n_positions, fpr, dtype=float),
    ).clipped()


def noisy_estimate(profile: PositionProfile, sigma: float, seed: int) -> PositionProfile:
    """Add Gaussian calibration noise to TPR/FPR estimates."""

    rng = np.random.default_rng(seed)
    return PositionProfile(
        tpr=profile.tpr + rng.normal(0.0, sigma, size=profile.tpr.shape),
        fpr=profile.fpr + rng.normal(0.0, sigma, size=profile.fpr.shape),
    ).clipped()


def sparse_grid_interpolate(profile: PositionProfile, k_grid: int = 11) -> PositionProfile:
    """Interpolate a full profile from K fixed grid positions."""

    n = len(profile.tpr)
    grid = np.unique(np.round(np.linspace(0, n - 1, k_grid)).astype(int))
    all_pos = np.arange(n)
    return PositionProfile(
        tpr=np.interp(all_pos, grid, profile.tpr[grid]),
        fpr=np.interp(all_pos, grid, profile.fpr[grid]),
    ).clipped()


def profile_to_jsonable(profile: PositionProfile) -> dict[str, list[float]]:
    return {"tpr": profile.tpr.tolist(), "fpr": profile.fpr.tolist()}


def profile_from_jsonable(data: dict[str, list[float]]) -> PositionProfile:
    return PositionProfile(tpr=np.array(data["tpr"], dtype=float), fpr=np.array(data["fpr"], dtype=float)).clipped()
