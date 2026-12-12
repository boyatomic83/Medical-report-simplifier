"""N1C: a small lossless codec for Neuralink N1 electrode recordings.

Pipeline per file:
  int16 samples -> exact 10-bit ADC codes -> integer LPC prediction -> residuals
  -> context-adaptive binary range coder, contexts from recent residual energy.
Everything is integer and causal, so it could run sample-by-sample on an implant.
"""
import struct

import numpy as np
from numba import njit

N_CODES = 1024
# Exact map from 10-bit ADC code to the int16 value stored in the WAV files.
CODE_TO_INT16 = np.trunc((np.arange(N_CODES) - 511.5) * 65535 / 1023 - 0.5).astype(np.int16)

QBITS = 12            # fixed-point precision of LPC coefficients
NCTX = 24             # residual-energy contexts
ONE = 1 << 16         # probability scale
PMIN = 48
TOP = 1 << 24
MASK32 = 0xFFFFFFFF
PAD = 64

# Flat model layout: every binary decision has its own adaptive probability slot.
TREE0 = 0                         # class bit-tree: NCTX x 16 nodes
MANT0 = TREE0 + NCTX * 16         # top mantissa bit: 16 classes x 8 energy groups
REST0 = MANT0 + 16 * 8            # lower mantissa bits: 16 classes x 16 positions
SIGN0 = REST0 + 16 * 16           # sign: 3 x 3 previous-sign states
NMODEL = SIGN0 + 9


def int16_to_codes(x):
    k = np.clip(np.searchsorted(CODE_TO_INT16, x), 0, N_CODES - 1)
    if not np.array_equal(CODE_TO_INT16[k], x):
        raise ValueError("samples are not on the 10-bit ADC grid")
    return k.astype(np.int64)


def fit_lpc(k, order):
    """Least-squares LPC on centred codes, quantised to Q12 integers."""
    if order == 0:
        return np.zeros(0, np.int64)
    x = k.astype(np.float64) - 512.0
    X = np.stack([x[order - j - 1:len(x) - j - 1] for j in range(order)], 1)
    w = np.linalg.lstsq(X, x[order:], rcond=None)[0]
    return np.clip(np.round(w * (1 << QBITS)), -32768, 32767).astype(np.int64)


@njit(inline="always")
def _ctx_of(a):
    c = 0
    while a > 0 and c < NCTX - 1:   # ~0.4-octave buckets of the weighted recent |residual|
        a = (a * 3) >> 2
        c += 1
    return c


@njit(inline="always")
def _predict(hist, t, coef, order):
    acc = 0
    for j in range(order):
        acc += coef[j] * (hist[t - 1 - j] - 512)
    p = 512 + ((acc + (1 << (QBITS - 1))) >> QBITS)
    return min(max(p, 0), N_CODES - 1)


@njit(inline="always")
def _sgn(v):
    return 0 if v == 0 else (1 if v > 0 else 2)


@njit(inline="always")
def _adapt(P, Nc, i, bit, limit):
    n = Nc[i]
    if bit == 0:
        P[i] += (ONE - P[i]) // (n + 2)
    else:
        P[i] -= P[i] // (n + 2)
    P[i] = min(max(P[i], PMIN), ONE - PMIN)
    if n < limit:
        Nc[i] = n + 1


@njit(inline="always")
def _shift_low(st, out):
    # st = [low, range, cache, cache_size, pos]
    low = st[0]
    if (low & MASK32) < 0xFF000000 or (low >> 32) != 0:
        carry = low >> 32
        temp = st[2]
        while True:
            out[st[4]] = (temp + carry) & 0xFF
            st[4] += 1
            temp = 0xFF
            st[3] -= 1
            if st[3] == 0:
                break
        st[2] = (low >> 24) & 0xFF
    st[3] += 1
    st[0] = (low & 0x00FFFFFF) << 8


@njit(inline="always")
def _enc_bit(st, out, P, Nc, i, bit, limit):
    bound = (st[1] >> 16) * P[i]
    if bit == 0:
        st[1] = bound
    else:
        st[0] += bound
        st[1] -= bound
    _adapt(P, Nc, i, bit, limit)
    while st[1] < TOP:
        st[1] = (st[1] << 8) & MASK32
        _shift_low(st, out)


@njit(inline="always")
def _dec_bit(st, buf, P, Nc, i, limit):
    # st = [code, range, pos]
    bound = (st[1] >> 16) * P[i]
    if st[0] < bound:
        st[1] = bound
        bit = 0
    else:
        st[0] -= bound
        st[1] -= bound
        bit = 1
    _adapt(P, Nc, i, bit, limit)
    while st[1] < TOP:
        st[1] = (st[1] << 8) & MASK32
        byte = buf[st[2]] if st[2] < buf.shape[0] else 0
        st[2] += 1
        st[0] = ((st[0] << 8) | byte) & MASK32
    return bit


@njit(inline="always")
def _context(res, t):
    a = 2 * abs(res[t - 1]) + abs(res[t - 2]) + abs(res[t - 3]) + (abs(res[t - 4]) >> 1)
    return _ctx_of(a)


@njit(nogil=True)
def encode_codes(codes, coef, order, limit, delta):
    n = codes.shape[0]
    step = 2 * delta + 1
    hist = np.full(n + PAD, 512, np.int64)
    res = np.zeros(n + PAD, np.int64)
    P = np.full(NMODEL, ONE // 2, np.int64)
    Nc = np.zeros(NMODEL, np.int64)
    out = np.zeros(n * 3 + 64, np.uint8)
    st = np.array([0, MASK32, 0, 1, 0], np.int64)
    for i in range(n):
        t = i + PAD
        p = _predict(hist, t, coef, order)
        d = codes[i] - p
        if d >= 0:
            e = (d + delta) // step
        else:
            e = -((-d + delta) // step)
        hist[t] = min(max(p + e * step, 0), N_CODES - 1)  # what the decoder will see
        res[t] = e
        ctx = _context(res, t)
        m = abs(e)
        cls = 0
        while (m >> cls) > 0:
            cls += 1
        node = 1
        for s in range(3, -1, -1):                       # 4-bit class via bit tree
            bit = (cls >> s) & 1
            _enc_bit(st, out, P, Nc, TREE0 + ctx * 16 + node, bit, limit)
            node = node * 2 + bit
        if cls >= 2:
            for b in range(cls - 2, -1, -1):             # mantissa below the leading one
                bit = (m >> b) & 1
                if b == cls - 2:
                    idx = MANT0 + cls * 8 + (ctx >> 2)
                else:
                    idx = REST0 + cls * 16 + b
                _enc_bit(st, out, P, Nc, idx, bit, limit)
        if m > 0:
            _enc_bit(st, out, P, Nc, SIGN0 + _sgn(res[t - 1]) * 3 + _sgn(res[t - 2]), 1 if e < 0 else 0, limit)
    for _ in range(5):
        _shift_low(st, out)
    return out[:st[4]]


@njit(nogil=True)
def decode_codes(buf, n, coef, order, limit, delta):
    step = 2 * delta + 1
    hist = np.full(n + PAD, 512, np.int64)
    res = np.zeros(n + PAD, np.int64)
    P = np.full(NMODEL, ONE // 2, np.int64)
    Nc = np.zeros(NMODEL, np.int64)
    st = np.array([0, MASK32, 0], np.int64)
    for _ in range(5):
        byte = buf[st[2]] if st[2] < buf.shape[0] else 0
        st[2] += 1
        st[0] = ((st[0] << 8) | byte) & MASK32
    for i in range(n):
        t = i + PAD
        p = _predict(hist, t, coef, order)
        ctx = _context(res, t)
        node = 1
        for _s in range(4):
            node = node * 2 + _dec_bit(st, buf, P, Nc, TREE0 + ctx * 16 + node, limit)
        cls = node - 16
        m = 0
        if cls >= 1:
            m = 1 << (cls - 1)
            for b in range(cls - 2, -1, -1):
                if b == cls - 2:
                    idx = MANT0 + cls * 8 + (ctx >> 2)
                else:
                    idx = REST0 + cls * 16 + b
                m |= _dec_bit(st, buf, P, Nc, idx, limit) << b
        e = m
        if m > 0 and _dec_bit(st, buf, P, Nc, SIGN0 + _sgn(res[t - 1]) * 3 + _sgn(res[t - 2]), limit):
            e = -m
        res[t] = e
        hist[t] = min(max(p + e * step, 0), N_CODES - 1)
    return hist[PAD:]


@njit(nogil=True)
def lpc_residuals(codes, coef, order):
    """Integer prediction residuals exactly as the lossless encoder sees them."""
    n = codes.shape[0]
    hist = np.full(n + PAD, 512, np.int64)
    hist[PAD:] = codes
    out = np.empty(n, np.int64)
    for i in range(n):
        out[i] = hist[i + PAD] - _predict(hist, i + PAD, coef, order)
    return out


HEADER = struct.Struct("<IIBHB")  # sample_rate, n_samples, lpc order, adaptation limit, max error


def compress(samples, sample_rate, order=16, limit=1023, delta=0):
    """delta=0 is lossless; delta>0 guarantees |error| <= delta ADC codes on every sample."""
    codes = int16_to_codes(samples)
    coef = fit_lpc(codes, order)
    body = encode_codes(codes, coef, order, limit, delta)
    return HEADER.pack(sample_rate, len(codes), order, limit, delta) + coef.astype("<i2").tobytes() + body.tobytes()


def decompress(blob):
    sr, n, order, limit, delta = HEADER.unpack_from(blob, 0)
    off = HEADER.size
    coef = np.frombuffer(blob, "<i2", order, off).astype(np.int64)
    codes = decode_codes(np.frombuffer(blob, np.uint8, offset=off + 2 * order), n, coef, order, limit, delta)
    return sr, CODE_TO_INT16[codes]
