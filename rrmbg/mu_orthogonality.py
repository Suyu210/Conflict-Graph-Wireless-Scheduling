"""Finite-age spatial compatibility certificates for small MU groups.

This diagnostic uses normalized synthetic channels. It certifies group
conditioning under a supplied drift bound; it does not alter scheduling edges
or replace fresh local channel estimation for receive-combiner construction.
"""
from __future__ import annotations
from dataclasses import dataclass
import operator
import numpy as np


@dataclass(frozen=True)
class MUGroupCertificate:
    users: tuple[int, ...]
    coupling: float
    coupling_drift_per_ms: float
    coupling_limit: float
    max_age_ms: float | None
    initially_admissible: bool

    def coupling_bound(self, age_ms: float) -> float:
        if not np.isfinite(age_ms) or age_ms < 0:
            raise ValueError("age must be finite and nonnegative")
        return self.coupling + self.coupling_drift_per_ms * age_ms

    def valid_at(self, age_ms: float) -> bool:
        bound = self.coupling_bound(age_ms)
        return self.initially_admissible and bound <= self.coupling_limit

    def eigenvalue_lower_bound(self, age_ms: float) -> float:
        return max(0., 1. - self.coupling_bound(age_ms))


def _channels(vectors):
    vectors = np.asarray(vectors)
    if vectors.ndim != 2 or not vectors.shape[0] or not vectors.shape[1]:
        raise ValueError("channels must be a nonempty matrix with users in rows")
    if not np.isfinite(vectors).all():
        raise ValueError("channels must be finite")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1., atol=1e-10, rtol=1e-10):
        raise ValueError("channels must have unit norm")
    return vectors


def certify_mu_group(channel_vectors, users, drift_per_ms, *, coupling_limit=.5):
    """Gershgorin certificate with deterministic normalized-channel drift bounds.

    If ||h_u(t)-h_u(0)|| <= nu_u*t, each absolute Gram entry changes by at
    most (nu_u+nu_v)*t. The maximum row sum supplies the group certificate.
    A None expiry means no expiration under the supplied zero-drift assumption.
    """
    vectors = _channels(channel_vectors)
    users = tuple(operator.index(u) for u in users)
    if not users or len(set(users)) != len(users) or any(u < 0 or u >= len(vectors) for u in users):
        raise ValueError("users must be distinct valid indices")
    if len(users) > vectors.shape[1]:
        raise ValueError("group has more streams than spatial dimensions")
    if not np.isfinite(coupling_limit) or not 0 < coupling_limit < 1:
        raise ValueError("coupling limit must be between zero and one")
    drift = np.asarray(drift_per_ms, dtype=float)
    if drift.ndim == 0:
        drift = np.full(len(vectors), float(drift))
    if drift.shape != (len(vectors),) or not np.isfinite(drift).all() or (drift < 0).any():
        raise ValueError("supply one nonnegative finite drift bound per user")
    group = vectors[list(users)]
    gram = group.conj() @ group.T
    coupling = np.abs(gram)
    np.fill_diagonal(coupling, 0.)
    eta = float(coupling.sum(axis=1).max())
    speeds = drift[list(users)]
    row_drift = speeds[:, None] + speeds[None, :]
    np.fill_diagonal(row_drift, 0.)
    kappa = float(row_drift.sum(axis=1).max())
    admitted = eta <= coupling_limit
    expiry = (max(0., (coupling_limit-eta)/kappa) if kappa else
              None if admitted else 0.)
    return MUGroupCertificate(users, eta, kappa, float(coupling_limit), expiry, admitted)


def zero_forcing_combiner(channel_vectors):
    """Fresh unit-channel uplink combiner; rows of input are channel vectors.

    For A with channel columns, return L=(A* A)^(-1) A*, so L A=I.
    Singular groups must instead be separated or use another receiver design.
    """
    rows = _channels(channel_vectors)
    a = rows.T
    gram = a.conj().T @ a
    if len(rows) > rows.shape[1] or np.linalg.eigvalsh(gram)[0] <= 1e-12:
        raise ValueError("group must have full column rank")
    return np.linalg.solve(gram, a.conj().T)
