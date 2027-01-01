"""Productos por experto para Ampere. Solo se importa al entrenar con CUDA."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rows(X, W, Ends, Y, E: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
          TRANSPOSE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # El experto e recibe las teselas [floor(inicio/BM)+e, floor(fin/BM)+e].
    # La última puede estar vacía. No hay relleno en memoria ni lectura de
    # los tamaños en el host, incluso con expertos vacíos o muy desiguales.
    tile = tl.program_id(0)
    experts = tl.arange(0, triton.next_power_of_2(E))
    ends = tl.load(Ends + experts, experts < E, other=0)
    e = tl.sum(((experts < E) & (ends // BM + experts < tile)).to(tl.int32), 0)
    start = tl.load(Ends + e - 1, e > 0, other=0)
    end = tl.load(Ends + e)
    row = start + (tile - start // BM - e) * BM
    if row < end:
        m = row + tl.arange(0, BM)
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), tl.float32)
        for i in range(tl.cdiv(K, BK)):
            k = i * BK + tl.arange(0, BK)
            a = tl.load(X + m[:, None] * K + k[None, :],
                        (m[:, None] < end) & (k[None, :] < K), other=0.)
            if TRANSPOSE:
                w = k[:, None] * N + n[None, :]
            else:
                w = n[None, :] * K + k[:, None]
            b = tl.load(W + e * K * N + w, (k[:, None] < K) & (n[None, :] < N), other=0.)
            acc = tl.dot(a, b, acc)
        tl.store(Y + m[:, None] * N + n[None, :], acc, (m[:, None] < end) & (n[None, :] < N))


@triton.jit
def _dw(X, DY, Ends, DW, K: tl.constexpr, N: tl.constexpr,
        BN: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr):
    # Una sola reducción FP32 por tesela de dW, sin atómicos entre expertos.
    e = tl.program_id(2)
    start = tl.load(Ends + e - 1, e > 0, other=0)
    end = tl.load(Ends + e)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    acc = tl.zeros((BN, BK), tl.float32)
    for i in range(start, end, BM):
        m = i + tl.arange(0, BM)
        dy = tl.load(DY + m[:, None] * N + n[None, :],
                     (m[:, None] < end) & (n[None, :] < N), other=0.)
        x = tl.load(X + m[:, None] * K + k[None, :],
                    (m[:, None] < end) & (k[None, :] < K), other=0.)
        acc = tl.dot(tl.trans(dy), x, acc)
    tl.store(DW + e * N * K + n[:, None] * K + k[None, :], acc,
             (n[:, None] < N) & (k[None, :] < K))


def _product(x, w, ends, transpose):
    k = x.shape[1]
    n = w.shape[2 if transpose else 1]
    out = x.new_empty((len(x), n))
    grid = (len(x) // 64 + len(w), triton.cdiv(n, 64))
    _rows[grid](x, w, ends, out, len(w), k, n, transpose, 64, 64, 32)
    return out


class _ExpertMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, ends):
        x, w = x.contiguous(), w.contiguous()
        ctx.save_for_backward(x, w, ends)
        return _product(x, w, ends, False)

    @staticmethod
    def backward(ctx, dy):
        x, w, ends = ctx.saved_tensors
        dy = dy.contiguous()
        dx = _product(dy, w, ends, True)
        e, n, k = w.shape
        dw = torch.empty_like(w)
        _dw[(triton.cdiv(n, 64), triton.cdiv(k, 64), e)](x, dy, ends, dw, k, n, 64, 64, 32)
        return dx, dw, None


def ragged_mm(x, wt, *, offs):
    """Interfaz de grouped_mm para las dos proyecciones ReLU² de V5.4."""
    return _ExpertMM.apply(x, wt.mT, offs)
