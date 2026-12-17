"""Finite, auditable random-bit sources and discrete inverse-CDF sampling.

No network I/O, hidden reseeding, wraparound, or automatic source fallback.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np


class PoolExhausted(RuntimeError):
    """A read failed without consuming any bits."""


def validate_width(width: int) -> int:
    if not isinstance(width, (int, np.integer)) or width not in (16, 32):
        raise ValueError('width must be the integer 16 or 32')
    return int(width)


class BitPool:
    def __init__(self, bits, width=32, name='QRNG'):
        self.width = validate_width(width)
        bits = np.asarray(bits)
        if bits.ndim != 1 or not np.isin(bits, (0, 1)).all():
            raise ValueError('bits must be a one-dimensional binary array')
        self.bits = bits.astype(np.uint8, copy=True)
        self.bits.flags.writeable = False
        self.name = name
        self.position = 0
        self.draws = []
        self.sha256 = hashlib.sha256(self.bits.tobytes()).hexdigest()

    @classmethod
    def from_npy(cls, path, width=32, name='QRNG'):
        return cls(np.load(Path(path), allow_pickle=False), width, name)

    def take_uint(self, n=1):
        if not isinstance(n, (int, np.integer)) or n < 0:
            raise ValueError('n must be a nonnegative integer')
        needed = int(n) * self.width
        if needed > self.bits.size - self.position:
            raise PoolExhausted(f'{self.name}: requested {needed} bits; '
                                f'{self.bits.size - self.position} remain')
        chunk = self.bits[self.position:self.position + needed].reshape(n, self.width)
        weights = np.left_shift(np.uint64(1), np.arange(self.width - 1, -1, -1, dtype=np.uint64))
        values = chunk.astype(np.uint64) @ weights
        self.position += needed
        self.draws.extend(values.tolist())
        return values

    def uniform(self, n=1):
        return (self.take_uint(n).astype(np.float64) + 0.5) / (1 << self.width)

    def state(self):
        return dict(name=self.name, width=self.width, capacity_bits=int(self.bits.size),
                    consumed_bits=self.position, remaining_bits=int(self.bits.size - self.position),
                    remaining_draws=int((self.bits.size - self.position) // self.width),
                    tail_bits=int(self.bits.size % self.width), draws=len(self.draws),
                    binary_content_sha256=self.sha256)


class SystemRandomSource:
    def __init__(self, width=32):
        self.width = validate_width(width)
        self.name = 'CSPRNG'
        self.draws = []

    def take_uint(self, n=1):
        if not isinstance(n, (int, np.integer)) or n < 0:
            raise ValueError('n must be a nonnegative integer')
        values = np.frombuffer(os.urandom(int(n) * self.width // 8),
                               dtype=f'>u{self.width // 8}').astype(np.uint64)
        self.draws.extend(values.tolist())
        return values

    def uniform(self, n=1):
        return (self.take_uint(n).astype(np.float64) + 0.5) / (1 << self.width)

    def state(self):
        return dict(name=self.name, width=self.width, draws=len(self.draws),
                    consumed_bits=len(self.draws) * self.width)


def normalized(probs):
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 1 or p.size == 0 or not np.isfinite(p).all() or (p < 0).any() or p.sum() <= 0:
        raise ValueError('expected nonempty finite nonnegative probabilities with positive sum')
    return p / p.sum()


def sample_indices(probs, uniforms):
    p = normalized(probs)
    u = np.asarray(uniforms, dtype=np.float64)
    if not np.isfinite(u).all() or ((u < 0) | (u >= 1)).any():
        raise ValueError('uniform values must lie in [0, 1)')
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    return np.searchsorted(cdf, u, side='right')


def finite_probabilities(probs, width):
    """Exact target for midpoint w-bit uniforms, including boundary ties."""
    width = validate_width(width)
    cdf = np.cumsum(normalized(probs))
    cdf[-1] = 1.0
    thresholds = np.clip(np.ceil(cdf * (1 << width) - 0.5), 0, 1 << width).astype(np.int64)
    return np.diff(np.r_[0, thresholds]) / float(1 << width)
