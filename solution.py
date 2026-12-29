import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from gdnbench import reference
from gdnbench.model import rmsnorm_zc, rotate_half
from gdnbench.slots import Slots


@triton.jit
def _gated_rmsnorm_kernel(x_ptr, z_ptr, w_ptr, y_ptr, N, eps, D: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    if row >= N:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    x = tl.load(x_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(z_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    out = (x * rstd * w) * (z * tl.sigmoid(z))
    tl.store(y_ptr + row * D + cols, out.to(tl.bfloat16), mask=mask)


def gated_rmsnorm(x, z, weight, eps):
    N, D = x.shape
    y = torch.empty_like(x)
    _gated_rmsnorm_kernel[(N,)](x, z, weight, y, N, eps, D=D, BLOCK_D=triton.next_power_of_2(D))
    return y


@triton.jit
def _conv_decode_kernel(x_ptr, state_ptr, w_ptr, y_ptr, C, K: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = c < C
    state = state_ptr + b * C * K + c * K
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for j in tl.static_range(K - 1):
        v = tl.load(state + j + 1, mask=mask, other=0.0)
        tl.store(state + j, v, mask=mask)
        acc += v.to(tl.float32) * tl.load(w_ptr + c * K + j, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + b * C + c, mask=mask, other=0.0)
    tl.store(state + K - 1, x, mask=mask)
    acc += x.to(tl.float32) * tl.load(w_ptr + c * K + (K - 1), mask=mask, other=0.0).to(tl.float32)
    y = acc * tl.sigmoid(acc)
    tl.store(y_ptr + b * C + c, y.to(tl.bfloat16), mask=mask)


def conv1d_decode(x, conv_state, weight):
    B, C = x.shape
    K = weight.size(1)
    y = torch.empty_like(x)
    _conv_decode_kernel[(B, triton.cdiv(C, 256))](x, conv_state, weight, y, C, K=K, BLOCK=256)
    return y


@triton.jit
def _conv1d_prefill_kernel(x_ptr, w_ptr, y_ptr, state_ptr, T, C, K: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr):
    b, pid_t, pid_c = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C
    acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for j in tl.static_range(K):
        t_idx = t_offs - (K - 1) + j
        mask = ((t_idx >= 0) & (t_idx < T))[:, None] & c_mask[None, :]
        x_val = tl.load(x_ptr + b * T * C + t_idx[:, None] * C + c_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        w_val = tl.load(w_ptr + c_offs * K + j, mask=c_mask, other=0.0).to(tl.float32)
        acc += x_val * w_val[None, :]
    y_val = acc * tl.sigmoid(acc)
    tl.store(y_ptr + b * T * C + t_offs[:, None] * C + c_offs[None, :], y_val.to(tl.bfloat16), mask=(t_offs < T)[:, None] & c_mask[None, :])
    if pid_t == 0:
        for j in tl.static_range(K):
            st_t = T - K + j
            st_val = tl.load(x_ptr + b * T * C + st_t * C + c_offs, mask=(st_t >= 0) & (st_t < T) & c_mask, other=0.0)
            tl.store(state_ptr + b * C * K + c_offs * K + j, st_val, mask=c_mask)


def conv1d_prefill(x, weight):
    B, T, C = x.shape
    K = weight.size(1)
    y = torch.empty_like(x)
    conv_state = torch.empty((B, C, K), dtype=x.dtype, device=x.device)
    _conv1d_prefill_kernel[(B, triton.cdiv(T, 32), triton.cdiv(C, 64))](x, weight, y, conv_state, T, C, K=K, BLOCK_T=32, BLOCK_C=64)
    return y, conv_state


@triton.jit
def _gdn_decode_kernel(qkv_ptr, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr, state_ptr, out_ptr, H: tl.constexpr, D: tl.constexpr, BLOCK_V: tl.constexpr):
    b_idx, h_idx, v_tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    d_offs = tl.arange(0, D)
    v_offs = v_tile * BLOCK_V + tl.arange(0, BLOCK_V)
    base_qkv = b_idx * (3 * H * D)
    q = tl.load(qkv_ptr + base_qkv + h_idx * D + d_offs).to(tl.float32)
    k = tl.load(qkv_ptr + base_qkv + H * D + h_idx * D + d_offs).to(tl.float32)
    v = tl.load(qkv_ptr + base_qkv + 2 * H * D + h_idx * D + v_offs).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * (1.0 / tl.sqrt(float(D)))
    k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
    a_val = tl.load(a_ptr + b_idx * H + h_idx).to(tl.float32)
    b_val = tl.load(b_ptr + b_idx * H + h_idx).to(tl.float32)
    A_val = tl.load(A_log_ptr + h_idx).to(tl.float32)
    dt_val = tl.load(dt_bias_ptr + h_idx).to(tl.float32)
    sp = tl.where(a_val + dt_val > 20.0, a_val + dt_val, tl.log(1.0 + tl.exp(a_val + dt_val)))
    g = tl.exp(-tl.exp(A_val) * sp)
    beta = tl.sigmoid(b_val)
    s_ptrs = state_ptr + (b_idx * H + h_idx) * (D * D) + d_offs[:, None] * D + v_offs[None, :]
    S = tl.load(s_ptrs) * g
    delta = (v - tl.sum(S * k[:, None], axis=0)) * beta
    S = S + k[:, None] * delta[None, :]
    tl.store(s_ptrs, S)
    tl.store(out_ptr + (b_idx * H + h_idx) * D + v_offs, tl.sum(S * q[:, None], axis=0).to(tl.bfloat16))


def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    B = qkv.size(0)
    out = torch.empty((B, 16, 128), dtype=qkv.dtype, device=qkv.device)
    _gdn_decode_kernel[(B, 16, 4)](qkv, a, b, A_log, dt_bias, state, out, H=16, D=128, BLOCK_V=32)
    return out



@triton.jit
def _fused_prep_and_wy_kernel(
    qkv_ptr, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr,
    w_ptr, u_ptr, q_exp_ptr, k_rem_ptr, attn_ptr, g_last_ptr,
    T, N_CHUNKS, H: tl.constexpr, C: tl.constexpr, D: tl.constexpr
):
    bh, cid = tl.program_id(0), tl.program_id(1)
    b_idx, h_idx = bh // H, bh % H
    c_offs = tl.arange(0, C)
    t_offs = cid * C + c_offs
    t_mask = t_offs < T

    # 1. Load a, b & compute gates directly in registers (zero intermediate HBM buffers!)
    ab_off = (b_idx * T + t_offs) * H + h_idx
    a_val = tl.load(a_ptr + ab_off, mask=t_mask, other=0.0).to(tl.float32)
    b_val = tl.load(b_ptr + ab_off, mask=t_mask, other=0.0).to(tl.float32)
    A_val = tl.load(A_log_ptr + h_idx).to(tl.float32)
    dt_val = tl.load(dt_bias_ptr + h_idx).to(tl.float32)
    sp = tl.where(a_val + dt_val > 20.0, a_val + dt_val, tl.log(1.0 + tl.exp(a_val + dt_val)))
    g_raw = tl.where(t_mask, -tl.exp(A_val) * sp, 0.0)
    beta = tl.where(t_mask, tl.sigmoid(b_val), 0.0)

    g = tl.cumsum(g_raw, axis=0)
    decay = tl.where(c_offs[:, None] >= c_offs[None, :], tl.exp(tl.minimum(g[:, None] - g[None, :], 0.0)), 0.0)

    # 2. Load Q, K, V directly from QKV & L2-normalize in registers!
    d0, d1 = tl.arange(0, 64), 64 + tl.arange(0, 64)
    qkv_base = (b_idx * T + t_offs[:, None]) * (3 * H * D) + h_idx * D
    q0 = tl.load(qkv_ptr + qkv_base + d0[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
    q1 = tl.load(qkv_ptr + qkv_base + d1[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
    k0 = tl.load(qkv_ptr + qkv_base + H * D + d0[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
    k1 = tl.load(qkv_ptr + qkv_base + H * D + d1[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)

    q_rstd = tl.rsqrt(tl.sum(q0 * q0, axis=1) + tl.sum(q1 * q1, axis=1) + 1e-6) * (1.0 / tl.sqrt(float(D)))
    k_rstd = tl.rsqrt(tl.sum(k0 * k0, axis=1) + tl.sum(k1 * k1, axis=1) + 1e-6)
    q0, q1 = q0 * q_rstd[:, None], q1 * q_rstd[:, None]
    k0, k1 = k0 * k_rstd[:, None], k1 * k_rstd[:, None]

    # 3. Tensor-Core Gram & Attention matrices + 4x8 block WY solver
    k0_h, k1_h = k0.to(tl.float16), k1.to(tl.float16)
    kkt = tl.dot((k0 * beta[:, None]).to(tl.float16), tl.trans(k0_h)) + tl.dot((k1 * beta[:, None]).to(tl.float16), tl.trans(k1_h))
    qkt = tl.dot(q0.to(tl.float16), tl.trans(k0_h)) + tl.dot(q1.to(tl.float16), tl.trans(k1_h))
    tl.store(attn_ptr + (bh * N_CHUNKS + cid) * C * C + c_offs[:, None] * C + c_offs[None, :], (qkt * decay).to(tl.float16))

    A = tl.where(c_offs[:, None] > c_offs[None, :], kkt * decay, 0.0)
    eye = tl.where(c_offs[:, None] == c_offs[None, :], 1.0, 0.0)
    blk_same = (c_offs[:, None] // 8) == (c_offs[None, :] // 8)
    L_diag = tl.where(blk_same, -A, 0.0)
    L2 = tl.dot(L_diag.to(tl.float16), L_diag.to(tl.float16))
    L4 = tl.dot(L2.to(tl.float16), L2.to(tl.float16))
    D_inv = tl.dot(tl.dot((eye + L_diag).to(tl.float16), (eye + L2).to(tl.float16)).to(tl.float16), (eye + L4).to(tl.float16))
    B_step = -tl.dot(D_inv.to(tl.float16), tl.where(blk_same, 0.0, A).to(tl.float16))
    B2 = tl.dot(B_step.to(tl.float16), B_step.to(tl.float16))
    M_inv_h = tl.dot(tl.dot((eye + B_step).to(tl.float16), (eye + B2).to(tl.float16)).to(tl.float16), D_inv.to(tl.float16)).to(tl.float16)

    g_exp = tl.exp(g)
    last_g = tl.sum(tl.where(c_offs == (C - 1), g, 0.0), axis=0)
    rem_exp = tl.exp(tl.minimum(last_g - g, 0.0))
    tl.store(g_last_ptr + bh * N_CHUNKS + cid, tl.exp(last_g))

    b0 = (bh * N_CHUNKS + cid) * C * D + c_offs[:, None] * D + d0[None, :]
    b1 = (bh * N_CHUNKS + cid) * C * D + c_offs[:, None] * D + d1[None, :]
    v0 = tl.load(qkv_ptr + qkv_base + 2 * H * D + d0[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
    v1 = tl.load(qkv_ptr + qkv_base + 2 * H * D + d1[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)

    tl.store(w_ptr + b0, tl.dot(M_inv_h, (k0 * (beta * g_exp)[:, None]).to(tl.float16)).to(tl.float16))
    tl.store(w_ptr + b1, tl.dot(M_inv_h, (k1 * (beta * g_exp)[:, None]).to(tl.float16)).to(tl.float16))
    tl.store(u_ptr + b0, tl.dot(M_inv_h, (v0 * beta[:, None]).to(tl.float16)).to(tl.float16))
    tl.store(u_ptr + b1, tl.dot(M_inv_h, (v1 * beta[:, None]).to(tl.float16)).to(tl.float16))
    tl.store(q_exp_ptr + b0, (q0 * g_exp[:, None]).to(tl.float16))
    tl.store(q_exp_ptr + b1, (q1 * g_exp[:, None]).to(tl.float16))
    tl.store(k_rem_ptr + b0, (k0 * rem_exp[:, None]).to(tl.float16))
    tl.store(k_rem_ptr + b1, (k1 * rem_exp[:, None]).to(tl.float16))


@triton.jit
def _gdn_state_pass_kernel(w_ptr, u_ptr, k_rem_ptr, g_last_ptr, s_hist_ptr, state_ptr, N_CHUNKS, H: tl.constexpr, C: tl.constexpr, D: tl.constexpr, BLOCK_V: tl.constexpr):
    b_idx, h_idx, v_tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    bh = b_idx * H + h_idx
    c_offs = tl.arange(0, C)
    v_offs = v_tile * BLOCK_V + tl.arange(0, BLOCK_V)
    d0, d1 = tl.arange(0, 64), 64 + tl.arange(0, 64)
    S0 = tl.zeros((64, BLOCK_V), dtype=tl.float32)
    S1 = tl.zeros((64, BLOCK_V), dtype=tl.float32)
    for cid in range(N_CHUNKS):
        sh_base = (bh * N_CHUNKS + cid) * (D * D)
        tl.store(s_hist_ptr + sh_base + d0[:, None] * D + v_offs[None, :], S0.to(tl.float16))
        tl.store(s_hist_ptr + sh_base + d1[:, None] * D + v_offs[None, :], S1.to(tl.float16))
        cb = (bh * N_CHUNKS + cid) * C * D
        w0 = tl.load(w_ptr + cb + c_offs[:, None] * D + d0[None, :])
        w1 = tl.load(w_ptr + cb + c_offs[:, None] * D + d1[None, :])
        u_ptr_tile = u_ptr + cb + c_offs[:, None] * D + v_offs[None, :]
        u_t = tl.load(u_ptr_tile).to(tl.float32)
        v_new_h = (u_t - tl.dot(w0, S0.to(tl.float16)) - tl.dot(w1, S1.to(tl.float16))).to(tl.float16)
        tl.store(u_ptr_tile, v_new_h)
        g_last = tl.load(g_last_ptr + bh * N_CHUNKS + cid)
        kr0 = tl.load(k_rem_ptr + cb + c_offs[:, None] * D + d0[None, :])
        kr1 = tl.load(k_rem_ptr + cb + c_offs[:, None] * D + d1[None, :])
        S0 = S0 * g_last + tl.dot(tl.trans(kr0), v_new_h)
        S1 = S1 * g_last + tl.dot(tl.trans(kr1), v_new_h)
    sb = state_ptr + bh * (D * D)
    tl.store(sb + d0[:, None] * D + v_offs[None, :], S0)
    tl.store(sb + d1[:, None] * D + v_offs[None, :], S1)


@triton.jit
def _gdn_parallel_out_kernel(q_exp_ptr, v_new_ptr, attn_ptr, s_hist_ptr, out_ptr, T, N_CHUNKS, H: tl.constexpr, C: tl.constexpr, D: tl.constexpr):
    bh, cid, v_half = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    b_idx, h_idx = bh // H, bh % H
    c_offs = tl.arange(0, C)
    d0, d1 = tl.arange(0, 64), 64 + tl.arange(0, 64)
    v_offs = v_half * 64 + tl.arange(0, 64)

    cb = (bh * N_CHUNKS + cid) * C * D
    sh = (bh * N_CHUNKS + cid) * (D * D)
    q0 = tl.load(q_exp_ptr + cb + c_offs[:, None] * D + d0[None, :])
    q1 = tl.load(q_exp_ptr + cb + c_offs[:, None] * D + d1[None, :])
    S0 = tl.load(s_hist_ptr + sh + d0[:, None] * D + v_offs[None, :])
    S1 = tl.load(s_hist_ptr + sh + d1[:, None] * D + v_offs[None, :])
    attn = tl.load(attn_ptr + (bh * N_CHUNKS + cid) * C * C + c_offs[:, None] * C + c_offs[None, :])
    vn = tl.load(v_new_ptr + cb + c_offs[:, None] * D + v_offs[None, :])

    o_t = tl.dot(q0, S0) + tl.dot(q1, S1) + tl.dot(attn, vn)
    t_offs = cid * C + c_offs
    tl.store(out_ptr + (b_idx * T + t_offs[:, None]) * (H * D) + h_idx * D + v_offs[None, :], o_t.to(tl.bfloat16), mask=(t_offs < T)[:, None])


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    B, T, _ = qkv.shape
    H, D, C = 16, 128, 32
    Tp = ((T + C - 1) // C) * C
    N = Tp // C
    w_buf = torch.empty((B, H, Tp, D), dtype=torch.float16, device=qkv.device)
    u_buf = torch.empty((B, H, Tp, D), dtype=torch.float16, device=qkv.device)
    q_exp_buf = torch.empty((B, H, Tp, D), dtype=torch.float16, device=qkv.device)
    k_rem_buf = torch.empty((B, H, Tp, D), dtype=torch.float16, device=qkv.device)
    attn_buf = torch.empty((B * H, N, C, C), dtype=torch.float16, device=qkv.device)
    g_last_buf = torch.empty((B * H, N), dtype=torch.float32, device=qkv.device)
    s_hist_buf = torch.empty((B * H, N, D, D), dtype=torch.float16, device=qkv.device)

    _fused_prep_and_wy_kernel[(B * H, N)](qkv, a, b, A_log, dt_bias, w_buf, u_buf, q_exp_buf, k_rem_buf, attn_buf, g_last_buf, T, N, H=H, C=C, D=D, num_stages=1, num_warps=4)
    state = torch.empty((B, H, D, D), dtype=torch.float32, device=qkv.device)
    _gdn_state_pass_kernel[(B, H, 2)](w_buf, u_buf, k_rem_buf, g_last_buf, s_hist_buf, state, N, H=H, C=C, D=D, BLOCK_V=64, num_stages=1, num_warps=4)
    out = torch.empty((B, T, H, D), dtype=qkv.dtype, device=qkv.device)
    _gdn_parallel_out_kernel[(B * H, N, 2)](q_exp_buf, u_buf, attn_buf, s_hist_buf, out, T, N, H=H, C=C, D=D, num_stages=1, num_warps=4)
    return out, state


@triton.jit
def _gqa_decode_attn_kernel(q_ptr, k_cache_ptr, v_cache_ptr, out_ptr, pos_ptr, scale, MAX_SEQ, N_HEADS: tl.constexpr, N_KV: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_T: tl.constexpr):
    b, h = tl.program_id(0), tl.program_id(1)
    kv_h = h // (N_HEADS // N_KV)
    num_tokens = tl.load(pos_ptr) + 1
    d_offs = tl.arange(0, HEAD_DIM)
    q = tl.load(q_ptr + (b * N_HEADS + h) * HEAD_DIM + d_offs).to(tl.float32) * scale
    m_i, l_i = -float("inf"), 0.0
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    kv_base = (b * N_KV + kv_h) * MAX_SEQ * HEAD_DIM
    for start_t in range(0, num_tokens, BLOCK_T):
        t_offs = start_t + tl.arange(0, BLOCK_T)
        t_mask = t_offs < num_tokens
        k_block = tl.load(k_cache_ptr + kv_base + t_offs[:, None] * HEAD_DIM + d_offs[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
        v_block = tl.load(v_cache_ptr + kv_base + t_offs[:, None] * HEAD_DIM + d_offs[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
        scores = tl.where(t_mask, tl.sum(k_block * q[None, :], axis=1), -float("inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=0))
        alpha, p = tl.exp(m_i - m_new), tl.exp(scores - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v_block, axis=0)
        m_i = m_new
    tl.store(out_ptr + (b * N_HEADS + h) * HEAD_DIM + d_offs, (acc / l_i).to(tl.bfloat16))


@triton.jit
def _kv_write_kernel(k_src, v_src, k_dst, v_dst, pos_ptr, MAX_SEQ, HEAD_DIM: tl.constexpr, N_KV: tl.constexpr):
    b, kv_h = tl.program_id(0), tl.program_id(1)
    pos = tl.load(pos_ptr)
    d = tl.arange(0, HEAD_DIM)
    src_off = (b * N_KV + kv_h) * HEAD_DIM + d
    dst_off = ((b * N_KV + kv_h) * MAX_SEQ + pos) * HEAD_DIM + d
    tl.store(k_dst + dst_off, tl.load(k_src + src_off))
    tl.store(v_dst + dst_off, tl.load(v_src + src_off))


@triton.jit
def _rmsnorm_zc_kernel(x_ptr, w_ptr, y_ptr, N, eps, D: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    x = tl.load(x_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    out = x * rstd * (1.0 + w)
    tl.store(y_ptr + row * D + cols, out.to(tl.bfloat16), mask=mask)


def fast_fast_rmsnorm_zc(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_shape = x.shape
    D = orig_shape[-1]
    x_2d = x.contiguous().view(-1, D)
    N = x_2d.size(0)
    y = torch.empty_like(x_2d)
    _rmsnorm_zc_kernel[(N,)](x_2d, weight, y, N, eps, D=D, BLOCK_D=triton.next_power_of_2(D))
    return y.view(orig_shape)


BUCKETS = (1, 2, 4, 8, 16, 32, 64)
MAX_B = 64
MAX_SEQ = 4352


@triton.jit
def _rmsnorm_zc_kernel(x_ptr, w_ptr, y_ptr, N, eps, D: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    x = tl.load(x_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    out = x * rstd * (1.0 + w)
    tl.store(y_ptr + row * D + cols, out.to(tl.bfloat16), mask=mask)


def fast_rmsnorm_zc(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_shape = x.shape
    D = orig_shape[-1]
    x_2d = x.contiguous().view(-1, D)
    N = x_2d.size(0)
    y = torch.empty_like(x_2d)
    _rmsnorm_zc_kernel[(N,)](x_2d, weight, y, N, eps, D=D, BLOCK_D=triton.next_power_of_2(D))
    return y.view(orig_shape)


class Backbone:
    def __init__(self, weights: dict, dims):
        self.dims = dims
        self.device = weights["embed_tokens.weight"].device
        self.dtype = weights["embed_tokens.weight"].dtype
        self.slots = Slots(conv1d_prefill, conv1d_decode, gdn_prefill, gdn_decode, gated_rmsnorm)
        self.embed = weights["embed_tokens.weight"]
        self.final_norm = weights["norm.weight"]
        self.layers = []
        for i, t in enumerate(dims.layer_types):
            p = f"layers.{i}."
            gate_up = torch.cat((weights[p + "mlp.gate_proj.weight"], weights[p + "mlp.up_proj.weight"]), dim=0).contiguous()
            L = {"type": t, "in_norm": weights[p + "input_layernorm.weight"], "post_norm": weights[p + "post_attention_layernorm.weight"], "gate_up": gate_up, "down": weights[p + "mlp.down_proj.weight"]}
            if t == "linear_attention":
                q = p + "linear_attn."
                qkvzba = torch.cat((weights[q + "in_proj_qkv.weight"], weights[q + "in_proj_z.weight"], weights[q + "in_proj_b.weight"], weights[q + "in_proj_a.weight"]), dim=0).contiguous()
                L.update(qkvzba=qkvzba, out=weights[q + "out_proj.weight"], conv_w=weights[q + "conv1d.weight"].squeeze(1).contiguous(), A_log=weights[q + "A_log"].float().contiguous(), dt_bias=weights[q + "dt_bias"].float().contiguous(), norm_w=weights[q + "norm.weight"].float().contiguous())
            else:
                q = p + "self_attn."
                qkv_attn = torch.cat((weights[q + "q_proj.weight"], weights[q + "k_proj.weight"], weights[q + "v_proj.weight"]), dim=0).contiguous()
                L.update(qkv_attn=qkv_attn, o=weights[q + "o_proj.weight"], q_norm=weights[q + "q_norm.weight"], k_norm=weights[q + "k_norm.weight"])
            self.layers.append(L)
        inv_freq = 1.0 / (dims.rope_theta ** (torch.arange(0, dims.rotary_dim, 2, dtype=torch.float, device=self.device) / dims.rotary_dim))
        pos = torch.arange(0, MAX_SEQ, device=self.device, dtype=torch.float)
        emb = torch.cat((pos[:, None] * inv_freq[None], pos[:, None] * inv_freq[None]), dim=-1)
        self.cos_table, self.sin_table = emb.cos().to(self.dtype).contiguous(), emb.sin().to(self.dtype).contiguous()
        self.conv_cache = {i: torch.zeros((MAX_B, dims.conv_dim, dims.conv_k), device=self.device, dtype=self.dtype) for i in dims.gdn_layers}
        self.ssm_cache = {i: torch.zeros((MAX_B, dims.lin_heads, dims.lin_dk, dims.lin_dv), device=self.device, dtype=self.float32 if hasattr(self, "float32") else torch.float32) for i in dims.gdn_layers}
        self.k_cache = {i: torch.zeros((MAX_B, dims.n_kv_heads, MAX_SEQ, dims.head_dim), device=self.device, dtype=self.dtype) for i in dims.attn_layers}
        self.v_cache = {i: torch.zeros((MAX_B, dims.n_kv_heads, MAX_SEQ, dims.head_dim), device=self.device, dtype=self.dtype) for i in dims.attn_layers}
        self.static_ids = torch.zeros((MAX_B,), device=self.device, dtype=torch.long)
        self.static_pos = torch.zeros((1,), device=self.device, dtype=torch.long)
        self.static_logits = torch.zeros((MAX_B, dims.vocab), device=self.device, dtype=self.dtype)
        self.graph_pool = torch.cuda.graph_pool_handle()
        self.graphs = {}
        self._capture_bucket(1)

    def _capture_bucket(self, bucket_b: int):
        saved_pos = self.static_pos.clone()
        saved_conv = {i: self.conv_cache[i][:bucket_b].clone() for i in self.dims.gdn_layers}
        saved_ssm = {i: self.ssm_cache[i][:bucket_b].clone() for i in self.dims.gdn_layers}
        saved_k = {i: self.k_cache[i][:bucket_b, :, :2].clone() for i in self.dims.attn_layers}
        saved_v = {i: self.v_cache[i][:bucket_b, :, :2].clone() for i in self.dims.attn_layers}
        self.static_pos.fill_(1)
        for _ in range(3):
            out = self._decode_forward_static(bucket_b)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.graph_pool):
            out = self._decode_forward_static(bucket_b)
            self.static_logits[:bucket_b].copy_(out)
        self.graphs[bucket_b] = g
        self.static_pos.copy_(saved_pos)
        for i in self.dims.gdn_layers:
            self.conv_cache[i][:bucket_b].copy_(saved_conv[i])
            self.ssm_cache[i][:bucket_b].copy_(saved_ssm[i])
        for i in self.dims.attn_layers:
            self.k_cache[i][:bucket_b, :, :2].copy_(saved_k[i])
            self.v_cache[i][:bucket_b, :, :2].copy_(saved_v[i])

    @torch.no_grad()
    def _decode_forward_static(self, B: int):
        d = self.dims
        h = F.embedding(self.static_ids[:B], self.embed)
        cos, sin = self.cos_table[self.static_pos][None, None], self.sin_table[self.static_pos][None, None]
        C, Z, H = d.conv_dim, d.lin_heads * d.lin_dv, d.lin_heads
        q_dim, kv_dim = d.n_heads * 2 * d.head_dim, d.n_kv_heads * d.head_dim
        for i, L in enumerate(self.layers):
            r, x = h, fast_rmsnorm_zc(h, L["in_norm"], d.eps)
            if L["type"] == "linear_attention":
                qkv, z, b_in, a_in = F.linear(x, L["qkvzba"]).split((C, Z, H, H), dim=-1)
                q1 = self.slots.conv1d_decode(qkv.contiguous(), self.conv_cache[i][:B], L["conv_w"])
                o = self.slots.gdn_decode(q1.contiguous(), a_in.contiguous(), b_in.contiguous(), L["A_log"], L["dt_bias"], self.ssm_cache[i][:B])
                y = self.slots.gated_rmsnorm(o.reshape(-1, d.lin_dv).contiguous(), z.reshape(-1, d.lin_dv).contiguous(), L["norm_w"], d.eps)
                x = F.linear(y.reshape(B, -1), L["out"])
            else:
                qg, k, v = F.linear(x, L["qkv_attn"]).split((q_dim, kv_dim, kv_dim), dim=-1)
                q, gate = qg.view(B, 1, d.n_heads, 2 * d.head_dim).chunk(2, dim=-1)
                gate = gate.reshape(B, -1)
                q = fast_rmsnorm_zc(q, L["q_norm"], d.eps).transpose(1, 2)
                k = fast_rmsnorm_zc(k.view(B, 1, d.n_kv_heads, d.head_dim), L["k_norm"], d.eps).transpose(1, 2)
                v = v.view(B, 1, d.n_kv_heads, d.head_dim).transpose(1, 2)
                rd = d.rotary_dim
                q = torch.cat((q[..., :rd] * cos + rotate_half(q[..., :rd]) * sin, q[..., rd:]), dim=-1)
                k = torch.cat((k[..., :rd] * cos + rotate_half(k[..., :rd]) * sin, k[..., rd:]), dim=-1)
                _kv_write_kernel[(B, d.n_kv_heads)](k.contiguous(), v.contiguous(), self.k_cache[i], self.v_cache[i], self.static_pos, MAX_SEQ, HEAD_DIM=d.head_dim, N_KV=d.n_kv_heads)
                out = torch.empty_like(q)
                _gqa_decode_attn_kernel[(B, d.n_heads)](q.contiguous(), self.k_cache[i], self.v_cache[i], out, self.static_pos, d.head_dim ** -0.5, MAX_SEQ, N_HEADS=d.n_heads, N_KV=d.n_kv_heads, HEAD_DIM=d.head_dim, BLOCK_T=64)
                x = F.linear(out.transpose(1, 2).reshape(B, -1) * torch.sigmoid(gate), L["o"])
            h = r + x
            r = h
            gate_out, up_out = F.linear(fast_rmsnorm_zc(h, L["post_norm"], d.eps), L["gate_up"]).chunk(2, dim=-1)
            h = r + F.linear(F.silu(gate_out) * up_out, L["down"])
        return F.linear(fast_rmsnorm_zc(h, self.final_norm, d.eps), self.embed)

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor, max_len: int):
        d = self.dims
        B, T = input_ids.shape
        for i in d.gdn_layers:
            self.conv_cache[i][:B].zero_()
            self.ssm_cache[i][:B].zero_()
        for i in d.attn_layers:
            self.k_cache[i][:B, :, :max_len].zero_()
            self.v_cache[i][:B, :, :max_len].zero_()
        h = F.embedding(input_ids, self.embed)
        cos, sin = self.cos_table[:T][None, None], self.sin_table[:T][None, None]
        C, Z, H = d.conv_dim, d.lin_heads * d.lin_dv, d.lin_heads
        q_dim, kv_dim = d.n_heads * 2 * d.head_dim, d.n_kv_heads * d.head_dim
        for i, L in enumerate(self.layers):
            r, x = h, fast_rmsnorm_zc(h, L["in_norm"], d.eps)
            if L["type"] == "linear_attention":
                qkv, z, b_in, a_in = F.linear(x, L["qkvzba"]).split((C, Z, H, H), dim=-1)
                qkv, self.conv_cache[i][:B] = self.slots.conv1d_prefill(qkv.contiguous(), L["conv_w"])
                o, self.ssm_cache[i][:B] = self.slots.gdn_prefill(qkv.contiguous(), a_in.contiguous(), b_in.contiguous(), L["A_log"], L["dt_bias"])
                y = self.slots.gated_rmsnorm(o.reshape(-1, d.lin_dv).contiguous(), z.reshape(-1, d.lin_dv).contiguous(), L["norm_w"], d.eps)
                x = F.linear(y.reshape(B, T, -1), L["out"])
            else:
                qg, k, v = F.linear(x, L["qkv_attn"]).split((q_dim, kv_dim, kv_dim), dim=-1)
                q, gate = qg.view(B, T, d.n_heads, 2 * d.head_dim).chunk(2, dim=-1)
                gate = gate.reshape(B, T, -1)
                q = fast_rmsnorm_zc(q, L["q_norm"], d.eps).transpose(1, 2)
                k = fast_rmsnorm_zc(k.view(B, T, d.n_kv_heads, d.head_dim), L["k_norm"], d.eps).transpose(1, 2)
                v = v.view(B, T, d.n_kv_heads, d.head_dim).transpose(1, 2)
                rd = d.rotary_dim
                q = torch.cat((q[..., :rd] * cos + rotate_half(q[..., :rd]) * sin, q[..., rd:]), dim=-1)
                k = torch.cat((k[..., :rd] * cos + rotate_half(k[..., :rd]) * sin, k[..., rd:]), dim=-1)
                self.k_cache[i][:B, :, :T].copy_(k)
                self.v_cache[i][:B, :, :T].copy_(v)
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True, scale=d.head_dim ** -0.5)
                x = F.linear(out.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(gate), L["o"])
            h = r + x
            r = h
            gate_out, up_out = F.linear(fast_rmsnorm_zc(h, L["post_norm"], d.eps), L["gate_up"]).chunk(2, dim=-1)
            h = r + F.linear(F.silu(gate_out) * up_out, L["down"])
        h = fast_rmsnorm_zc(h[:, -1:], self.final_norm, d.eps)
        self.static_pos.fill_(T)
        return F.linear(h[:, 0], self.embed)

    @torch.no_grad()
    def decode(self, input_ids: torch.Tensor):
        B = input_ids.size(0)
        bucket_b = next(b for b in BUCKETS if b >= B)
        if bucket_b not in self.graphs:
            self._capture_bucket(bucket_b)
        self.static_ids[:B].copy_(input_ids)
        self.graphs[bucket_b].replay()
        self.static_pos.add_(1)
        return self.static_logits[:B].clone()
