from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


class ButterworthHighPass2:
    """Stateful 2nd-order Butterworth high-pass biquad filter in pure NumPy.

    Uses Direct Form II Transposed for numerical stability and seamless streaming
    across arbitrary chunk boundaries (no scipy dependency).
    """

    def __init__(self, cutoff_hz: float = 250.0, sample_rate_hz: int = 16000) -> None:
        if cutoff_hz <= 0.0 or cutoff_hz >= (sample_rate_hz / 2.0):
            raise ValueError(
                f"cutoff_hz must be in (0, Nyquist={sample_rate_hz / 2.0}), got {cutoff_hz}"
            )
        self.cutoff_hz = float(cutoff_hz)
        self.sample_rate_hz = int(sample_rate_hz)

        # RBJ Audio EQ Cookbook high-pass biquad with Butterworth Q = 1 / sqrt(2)
        omega0 = 2.0 * math.pi * self.cutoff_hz / self.sample_rate_hz
        cos_w = math.cos(omega0)
        sin_w = math.sin(omega0)
        q = 1.0 / math.sqrt(2.0)
        alpha = sin_w / (2.0 * q)

        a0 = 1.0 + alpha
        self._b0 = ((1.0 + cos_w) * 0.5) / a0
        self._b1 = (-(1.0 + cos_w)) / a0
        self._b2 = ((1.0 + cos_w) * 0.5) / a0
        self._a1 = (-2.0 * cos_w) / a0
        self._a2 = (1.0 - alpha) / a0

        self._z1 = 0.0
        self._z2 = 0.0

    def reset(self) -> None:
        self._z1 = 0.0
        self._z2 = 0.0

    def process_float32(self, samples: NDArray[np.float32]) -> NDArray[np.float32]:
        if samples.size == 0:
            return samples
        out = np.empty(samples.size, dtype=np.float32)
        b0 = self._b0
        b1 = self._b1
        b2 = self._b2
        a1 = self._a1
        a2 = self._a2
        z1 = self._z1
        z2 = self._z2

        for i in range(samples.size):
            x = float(samples[i])
            y = b0 * x + z1
            z1 = b1 * x - a1 * y + z2
            z2 = b2 * x - a2 * y
            out[i] = y

        self._z1 = z1
        self._z2 = z2
        return out

    def process_pcm16(self, pcm16: bytes) -> bytes:
        even = len(pcm16) - (len(pcm16) % 2)
        if even <= 0:
            return b""
        samples = np.frombuffer(pcm16[:even], dtype="<i2").astype(np.float32) / 32768.0
        filtered = self.process_float32(samples)
        clipped = np.clip(filtered * 32768.0, -32768.0, 32767.0).astype("<i2")
        return clipped.tobytes()
