"""Shortened binary BCH(96, 40, t=9) over GF(2^7) with P(x) = x^7 + x^3 + 1.

Shortened from BCH(127, 71, t=9) by dropping 31 high-order message positions.
Generator polynomial g(x) has degree 56 (8 cyclotomic cosets of size 7),
covering alpha^1 through alpha^18 (2*t = 18).
"""

from __future__ import annotations

import numpy as np


class BCH96_40:
    """Deterministic binary BCH(96, 40, t=9) encoder and Berlekamp-Massey decoder."""

    M = 7
    N_FULL = 127
    N = 96
    K = 40
    T = 9
    PARITY_BITS = 56
    PRIM_POLY = 0x89  # x^7 + x^3 + 1

    def __init__(self) -> None:
        self.exp, self.log = self._build_gf_tables()
        self.generator = self._build_generator_poly()
        assert len(self.generator) == self.PARITY_BITS + 1, (
            f"Expected degree-56 generator (len 57), got len {len(self.generator)}"
        )

    @classmethod
    def _build_gf_tables(cls) -> tuple[np.ndarray, np.ndarray]:
        exp = np.zeros(cls.N_FULL * 2, dtype=np.int32)
        log = np.full(cls.N_FULL + 1, -1, dtype=np.int32)
        x = 1
        for i in range(cls.N_FULL):
            exp[i] = x
            exp[i + cls.N_FULL] = x
            log[x] = i
            x <<= 1
            if x & (1 << cls.M):
                x ^= cls.PRIM_POLY
        return exp, log

    def gf_mul(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return int(self.exp[(int(self.log[a]) + int(self.log[b])) % self.N_FULL])

    def gf_div(self, a: int, b: int) -> int:
        if b == 0:
            raise ZeroDivisionError("Division by zero in GF(2^7)")
        if a == 0:
            return 0
        return int(self.exp[(int(self.log[a]) - int(self.log[b])) % self.N_FULL])

    def _gf_poly_mul(self, p: list[int], q: list[int]) -> list[int]:
        out = [0] * (len(p) + len(q) - 1)
        for i, pi in enumerate(p):
            if pi == 0:
                continue
            for j, qj in enumerate(q):
                if qj != 0:
                    out[i + j] ^= self.gf_mul(pi, qj)
        return out

    def _build_generator_poly(self) -> np.ndarray:
        """Multiply minimal polynomials of cyclotomic cosets covering alpha^1..alpha^(2t)."""
        covered: set[int] = set()
        # Polynomial stored ascending: poly[i] is coefficient of x^i
        g = [1]
        for root_exp in range(1, 2 * self.T + 1):
            if root_exp in covered:
                continue
            coset: list[int] = []
            cur = root_exp % self.N_FULL
            while cur not in coset:
                coset.append(cur)
                covered.add(cur)
                cur = (cur * 2) % self.N_FULL

            min_poly = [1]
            for e in coset:
                alpha_e = int(self.exp[e])
                min_poly = self._gf_poly_mul(min_poly, [alpha_e, 1])

            # Minimal polynomial over GF(2) must have coefficients in {0, 1}
            assert all(c in (0, 1) for c in min_poly), f"Non-binary minimal poly for coset {coset}"
            g = self._gf_poly_mul(g, min_poly)

        # Store descending (MSB-first: g[0]*x^56 + ... + g[56])
        return np.array(g[::-1], dtype=np.uint8)

    def encode(self, msg_bits: np.ndarray) -> np.ndarray:
        """Systematic encoding of 40 message bits into a 96-bit codeword (MSB-first)."""
        msg = np.asarray(msg_bits, dtype=np.uint8).ravel()
        if msg.size != self.K:
            raise ValueError(f"Expected {self.K} message bits, got {msg.size}")
        msg = (msg & 1).astype(np.uint8)

        work = np.zeros(self.N, dtype=np.uint8)
        work[: self.K] = msg

        gen = self.generator
        for i in range(self.K):
            if work[i]:
                work[i : i + self.PARITY_BITS + 1] ^= gen

        codeword = np.empty(self.N, dtype=np.uint8)
        codeword[: self.K] = msg
        codeword[self.K :] = work[self.K :]
        return codeword

    def _compute_syndromes(self, rx: np.ndarray) -> list[int]:
        """Compute 2t syndromes S_j = y(alpha^j) for j = 1..18."""
        syndromes: list[int] = []
        exp = self.exp
        log = self.log
        n_full = self.N_FULL
        for j in range(1, 2 * self.T + 1):
            acc = 0
            # Horner evaluation: rx[0]*x^95 + ... + rx[95]
            for bit in rx:
                if acc != 0:
                    acc = int(exp[(int(log[acc]) + j) % n_full])
                if bit:
                    acc ^= 1
            syndromes.append(acc)
        return syndromes

    def decode(self, rx_bits: np.ndarray) -> tuple[np.ndarray | None, int, bool]:
        """Decode a 96-bit received word.

        Returns (msg_bits_40 | None, num_errors_corrected, decode_ok).
        """
        rx = np.asarray(rx_bits, dtype=np.uint8).ravel()
        if rx.size != self.N:
            raise ValueError(f"Expected {self.N} bits, got {rx.size}")
        rx = (rx & 1).copy()

        syndromes = self._compute_syndromes(rx)
        if all(s == 0 for s in syndromes):
            return rx[: self.K].copy(), 0, True

        # Berlekamp-Massey over GF(2^7)
        C = [1]
        B = [1]
        L = 0
        m = 1
        b = 1
        for n in range(2 * self.T):
            d = syndromes[n]
            for i in range(1, L + 1):
                if C[i] != 0 and syndromes[n - i] != 0:
                    d ^= self.gf_mul(C[i], syndromes[n - i])
            if d == 0:
                m += 1
            else:
                T_poly = C.copy()
                factor = self.gf_div(d, b)
                needed_len = len(B) + m
                if len(C) < needed_len:
                    C.extend([0] * (needed_len - len(C)))
                for i, bi in enumerate(B):
                    if bi != 0:
                        C[i + m] ^= self.gf_mul(factor, bi)
                if 2 * L <= n:
                    L = n + 1 - L
                    B = T_poly
                    b = d
                    m = 1
                else:
                    m += 1

        # Trim trailing zeros in Lambda(x)
        while len(C) > 1 and C[-1] == 0:
            C.pop()
        deg = len(C) - 1
        if deg != L or L == 0 or L > self.T:
            return None, -1, False

        # Chien search strictly within shortened range [0, 95]
        error_positions: list[int] = []
        exp = self.exp
        log = self.log
        n_full = self.N_FULL
        for pos in range(self.N):
            # Evaluate Lambda(alpha^(-pos))
            x_inv_log = (n_full - pos) % n_full
            acc = C[0]
            cur_pow = 0
            for coeff in C[1:]:
                cur_pow = (cur_pow + x_inv_log) % n_full
                if coeff != 0:
                    acc ^= int(exp[(int(log[coeff]) + cur_pow) % n_full])
            if acc == 0:
                error_positions.append(pos)

        # Reject if roots found in [0, 95] != L (rejects shortened padding miscorrections)
        if len(error_positions) != L:
            return None, -1, False

        corrected = rx.copy()
        for pos in error_positions:
            # pos corresponds to x^pos -> index (N - 1 - pos) in MSB-first array
            corrected[self.N - 1 - pos] ^= 1

        # Re-verify all syndromes are zero after correction
        if any(s != 0 for s in self._compute_syndromes(corrected)):
            return None, -1, False

        return corrected[: self.K].copy(), L, True
