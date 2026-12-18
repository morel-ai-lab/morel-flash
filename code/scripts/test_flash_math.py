"""MoreL Flash 的独立 float64 数学参考；不导入训练代码或自动微分框架。

PYTHONDONTWRITEBYTECODE=1 py-math/bin/python -m pytest -p no:cacheprovider -q scripts/test_flash_math.py
"""

import numpy as np
import pytest
import sympy as sp
from numpy.testing import assert_allclose, assert_array_equal


EPS = 1e-5
RATES = (0.5, 15 / 16)
MODELS = ('flash', 'ssm', 'attention')


def sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -x))


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def norm(x, scale, shift):
    centered = x - x.mean(axis=-1, keepdims=True)
    inv = (np.mean(centered**2, axis=-1, keepdims=True) + EPS) ** -0.5
    unit = centered * inv
    return unit * scale + shift, (unit, inv, scale)


def norm_vjp(dout, cache):
    unit, inv, scale = cache
    q = dout * scale
    dx = inv * (q - q.mean(axis=1, keepdims=True)
                - unit * (q * unit).mean(axis=1, keepdims=True))
    return dx, (dout * unit).sum(axis=0), dout.sum(axis=0)


def recurrent(v, f):
    """f 广播为逐时间、逐通道保留率；初始状态与所有样本独立。"""
    state = np.zeros_like(v[0])
    out = np.empty_like(v)
    for i, rate in enumerate(np.broadcast_to(f, v.shape)):
        state = rate * state + (1 - rate) * v[i]
        out[i] = state
    return out


def scan(v, f):
    """倍增式仿射前缀：每轮同时合并不超过 step 的两段，不引用当轮新值。"""
    a = np.broadcast_to(f, v.shape).copy()
    b = (1 - a) * v
    step = 1
    while step < len(v):
        b[step:] = b[step:] + a[step:] * b[:-step]
        a[step:] = a[step:] * a[:-step]
        step *= 2
    return b


def flash(v, w):
    padded = np.pad(v, ((2, 0), (0, 0)))
    local = sum(w[j] * padded[2-j:2-j+len(v)] for j in range(3))
    fast, slow = (recurrent(v, a) for a in RATES)
    return local + (fast + slow) / 2


def flash_vjp(dm, v, w):
    dv, dw = np.zeros_like(v), np.zeros_like(w)
    for j in range(min(3, len(v))):
        dw[j] = (dm[j:] * v[:len(v)-j]).sum(axis=0)
        dv[:len(v)-j] += dm[j:] * w[j]
    for a in RATES:
        carry = np.zeros_like(v[0])
        for i in reversed(range(len(v))):
            carry = dm[i] / 2 + a * carry
            dv[i] += (1 - a) * carry
    return dv, dw


def ssm_vjp(dm, v, f, states):
    dv, dlogits = np.zeros_like(v), np.zeros_like(f)
    carry = np.zeros_like(v[0])
    for i in reversed(range(len(v))):
        ds = dm[i] + carry
        prev = states[i-1] if i else 0.0
        dlogits[i] = ds * (prev - v[i]) * f[i] * (1 - f[i])
        dv[i] = ds * (1 - f[i])
        carry = ds * f[i]
    return dv, dlogits


def attention(q, k, v):
    scores = (q @ k.T) / np.sqrt(q.shape[1])
    scores[np.triu_indices(len(q), k=1)] = -np.inf
    weights = softmax(scores)
    return weights @ v, weights


def attention_vjp(dm, q, k, v, weights):
    dw = dm @ v.T
    ds = weights * (dw - (dw * weights).sum(axis=1, keepdims=True))
    ds /= np.sqrt(q.shape[1])
    return ds @ k, ds.T @ q, weights.T @ dm


def gate(p, mode, tau):
    if mode == 'soft':
        return p
    if mode == 'binary':
        return (p >= tau).astype(float)
    if mode == 'token':
        return p * (p >= tau)
    if mode == 'layer':
        return p * (p[0] >= tau)
    raise ValueError(mode)


def soft_gate_vjp(dy, u, g, p, branch):
    # p 为 (T, 1)，不是独立的 d 个门；先对每行的 d 个输出做内积。
    delta = (dy * branch).sum(axis=1, keepdims=True) * p * (1 - p)
    return dy * p, delta @ g.T, u.T @ delta


# -------- 符号对照：只在代入数值后才转为浮点，独立于手写 VJP --------


def symbolic_vjp(outputs, variables, values, upstream):
    expr = sp.Matrix(outputs)
    substitutions = dict(zip(variables, values, strict=True))
    jac = expr.jacobian(variables)
    y = np.array(expr.evalf(25, subs=substitutions), dtype=float).ravel()
    grad = np.array(jac.evalf(25, subs=substitutions), dtype=float).T @ upstream
    return y, grad


def test_sympy_flash_impulse_kernel_and_vjp():
    t = 5
    v, w = sp.symbols('v:5'), sp.symbols('w:3')
    a, b = sp.Rational(1, 2), sp.Rational(15, 16)
    fast = slow = 0
    rows = []
    for i, value in enumerate(v):
        fast = a * fast + (1 - a) * value
        slow = b * slow + (1 - b) * value
        rows.append(sum(w[j] * v[i-j] for j in range(min(i+1, 3))) + (fast + slow) / 2)
        # 检查整个雅可比，包括对角线、有限抽头及未来严格为零的区域。
        for j in range(t):
            lag = i - j
            expected = 0
            if lag >= 0:
                expected = ((1-a)*a**lag + (1-b)*b**lag) / 2
                if lag < 3:
                    expected += w[lag]
            assert sp.diff(rows[-1], v[j]) == expected
    rng = np.random.default_rng(11)
    x, taps, dm = rng.normal(size=(t, 1)), rng.normal(size=(3, 1)), rng.normal(size=(t, 1))
    y, grad = symbolic_vjp(rows, v+w, np.r_[x[:, 0], taps[:, 0]], dm[:, 0])
    dv, dw = flash_vjp(dm, x, taps)
    assert_allclose(flash(x, taps)[:, 0], y, atol=1e-13, rtol=1e-13)
    assert_allclose(np.r_[dv[:, 0], dw[:, 0]], grad, atol=1e-13, rtol=1e-13)


def test_sympy_ssm_from_gate_logits():
    v, z = sp.symbols('v:4'), sp.symbols('z:4')
    states, s = [], 0
    for value, logit in zip(v, z):
        f = 1 / (1 + sp.exp(-logit))
        s = f * s + (1 - f) * value
        states.append(s)
    x, logits, dm = np.random.default_rng(12).normal(size=(3, 4, 1))
    y, grad = symbolic_vjp(states, v+z, np.r_[x[:, 0], logits[:, 0]], dm[:, 0])
    f = sigmoid(logits)
    actual = recurrent(x, f)
    dv, dz = ssm_vjp(dm, x, f, actual)
    assert_allclose(actual[:, 0], y, atol=1e-13, rtol=1e-13)
    assert_allclose(np.r_[dv[:, 0], dz[:, 0]], grad, atol=1e-13, rtol=1e-13)


def test_sympy_affine_layer_norm():
    x, scale, shift = sp.symbols('x:3'), sp.symbols('g:3'), sp.symbols('b:3')
    centered = [a - sum(x)/3 for a in x]
    std = sp.sqrt(sum(c*c for c in centered)/3 + sp.Rational(1, 100000))
    expr = [g*c/std + b for g, c, b in zip(scale, centered, shift)]
    z, gamma, beta, dout = np.random.default_rng(13).normal(size=(4, 3))
    y, grad = symbolic_vjp(expr, x+scale+shift, np.r_[z, gamma, beta], dout)
    out, cache = norm(z[None], gamma, beta)
    dx, dg, db = norm_vjp(dout[None], cache)
    assert_allclose(out[0], y, atol=1e-13, rtol=1e-13)
    assert_allclose(np.r_[dx[0], dg, db], grad, atol=1e-13, rtol=1e-13)
    assert_allclose(dx.sum(), 0, atol=1e-13)


def test_sympy_scalar_gate_is_broadcast():
    u, g, c = sp.symbols('u:3'), sp.symbols('g:3'), sp.symbols('c:3')
    p = 1 / (1 + sp.exp(-sum(a*b for a, b in zip(u, g))))
    x, weight, branch, dy = np.random.default_rng(14).normal(size=(4, 3))
    y, grad = symbolic_vjp([p*a for a in c], u+g+c, np.r_[x, weight, branch], dy)
    prob = sigmoid(x[None] @ weight[:, None])
    dc, du, dg = soft_gate_vjp(dy[None], x[None], weight[:, None], prob, branch[None])
    assert_allclose((prob * branch)[0], y, atol=1e-13, rtol=1e-13)
    assert_allclose(np.r_[du[0], dg[:, 0], dc[0]], grad, atol=1e-13, rtol=1e-13)


# -------- 独立的闭式核、并行组合、极端情况 --------


@pytest.mark.parametrize('length', [1, 2, 3, 7, 32, 65])
def test_closed_form_scan_recurrence_and_transpose(length):
    rng = np.random.default_rng(100 + length)
    v, w, dm = rng.normal(size=(length, 4)), rng.normal(size=(3, 4)), rng.normal(size=(length, 4))
    lag = np.arange(length)[:, None] - np.arange(length)[None, :]
    kernel = np.zeros((length, length, 4))
    for a in RATES:
        lower = np.zeros_like(lag, dtype=float)
        lower[lag >= 0] = (1-a) * a**lag[lag >= 0]
        assert_allclose(recurrent(v, a), lower @ v, rtol=1e-13, atol=1e-13)
        assert_allclose(scan(v, a), lower @ v, rtol=1e-13, atol=1e-13)
        kernel += lower[:, :, None] / 2
    for j in range(3):
        kernel[lag == j] += w[j]
    dv, dw = flash_vjp(dm, v, w)
    assert_allclose(flash(v, w), np.einsum('tic,ic->tc', kernel, v), atol=1e-13, rtol=1e-13)
    assert_allclose(dv, np.einsum('tic,tc->ic', kernel, dm), atol=1e-13, rtol=1e-13)
    assert_array_equal(dw[length:], 0)
    assert_allclose(flash(v, w)[0], (w[0]+9/32)*v[0], atol=1e-13, rtol=1e-13)
    # 变系数 SSM：按每个历史位置单独构造未来保留率之积。
    f = sigmoid(rng.normal(size=v.shape))
    closed = np.zeros_like(v)
    for t in range(length):
        for i in range(t+1):
            closed[t] += (1-f[i]) * np.prod(f[i+1:t+1], axis=0) * v[i]
    assert_allclose(recurrent(v, f), closed, atol=1e-13, rtol=1e-13)
    assert_allclose(scan(v, f), closed, atol=1e-13, rtol=1e-13)


def test_long_constant_impulse_and_unstable_counterexample():
    v = np.ones((2048, 2)) * [1.0, -3.0]
    impulse = np.zeros_like(v)
    impulse[0] = v[0]
    lag = np.arange(len(v))[:, None]
    for a in RATES:
        assert_allclose(recurrent(v, a), (1-a**(lag+1))*v, atol=1e-14, rtol=1e-13)
        assert_allclose(recurrent(impulse, a), (1-a)*a**lag*v[0], atol=1e-300, rtol=1e-12)
    assert_array_equal(recurrent(v, 0), v)
    assert_array_equal(recurrent(v, 1), 0)
    assert abs(recurrent(impulse[:16], 2)[-1, 0]) == 2**15
    # 零局部核后远期梯度来自慢尺度，非任意长距离的恒等传递。
    dv, _ = flash_vjp(impulse[::-1], v, np.zeros((3, 2)))
    assert 0 < dv[0, 0] < 1e-50


def test_flash_output_adjoint_and_truncation_bounds():
    rng = np.random.default_rng(130)
    v, dm = rng.uniform(-1, 1, (2, 128, 3))
    w = rng.normal(size=(3, 3))
    bound = 1 + abs(w).sum(axis=0)
    actual = flash(v, w)
    dv, _ = flash_vjp(dm, v, w)
    assert np.all(np.abs(actual) <= np.max(abs(v)) * bound)
    assert np.all(np.abs(dv) <= np.max(abs(dm)) * bound)
    for k in (3, 13, 64):
        truncated = flash(v[-k:], w)[-1]
        tail = sum(a**k for a in RATES) / 2
        assert np.max(abs(actual[-1] - truncated)) <= np.max(abs(v)) * tail
    # 有限的全 1 输入从下侧逼近相同的尾界，因此不能忽略慢尺度。
    ones = np.ones_like(v)
    loss = flash(ones, w)[-1] - flash(ones[-3:], w)[-1]
    assert_allclose(loss, sum(a**3 - a**len(v) for a in RATES)/2, atol=1e-14, rtol=1e-13)


def test_constant_ln_and_saturated_nonlinearities():
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        x = np.full((2, 4), 1e9)
        y, cache = norm(x, np.ones(4), np.arange(4))
        dx, _, _ = norm_vjp(np.array([[1., -1., 0., 0.], [1., 1., 1., 1.]]), cache)
        assert_array_equal(y, np.broadcast_to(np.arange(4), x.shape))
        assert_allclose(dx[0], np.array([1, -1, 0, 0])/np.sqrt(EPS))
        assert_array_equal(dx[1], 0)
        assert_array_equal(sigmoid(np.array([-1000., 0., 1000.])), [0, 0.5, 1])
        q = np.full((3, 2), 1000.)
        v = np.arange(6.).reshape(3, 2)
        mixed, weights = attention(q, q, v)
        assert_array_equal(np.triu(weights, 1), 0)
        assert_allclose(weights.sum(axis=1), 1)
        assert_allclose(mixed, np.cumsum(v, axis=0)/np.arange(1, 4)[:, None])


def test_threshold_ties_and_skip_semantics():
    p = np.array([[0.5], [0.9], [0.1]])
    assert_array_equal(gate(p, 'binary', 0.5)[:, 0], [1, 1, 0])
    assert_array_equal(gate(p, 'token', 0.5)[:, 0], [0.5, 0.9, 0])
    assert_array_equal(gate(p, 'layer', 0.5), p)
    assert_array_equal(gate(p, 'layer', 0.6), 0)
    for policy in ('binary', 'token', 'layer'):
        assert_array_equal(gate(p, policy, 0), 1 if policy == 'binary' else p)
        assert_array_equal(gate(p, policy, 1), 0)


# -------- 从输入查表到交叉熵：三种模型的手工反传与中心差分 --------


def parameters(kind, d=4, width=6, vocab=5, classes=3):
    rng = np.random.default_rng(1234)

    def weight(rows, cols):
        return rng.normal(scale=0.4, size=(rows, cols))

    params = dict(E=weight(vocab, d), V=weight(d, d), O=weight(d, d),
                  A=weight(d, width), B=weight(width, d), W=weight(d, classes))
    for i in (1, 2, 3):
        params[f'scale{i}'] = rng.uniform(0.8, 1.2, size=d)
        params[f'shift{i}'] = rng.normal(scale=0.1, size=d)
    if kind == 'flash':
        params.update(w=weight(3, d), g=weight(d, 1))
    elif kind == 'ssm':
        params.update(F=weight(d, d))
    elif kind == 'attention':
        params.update(Q=weight(d, d), K=weight(d, d))
    else:
        raise ValueError(kind)
    return params


def position(length, d):
    index = np.arange(d)
    phase = np.arange(length)[:, None] / 10000**(2 * (index // 2) / d)
    return np.where(index % 2 == 0, np.sin(phase), np.cos(phase))


def model(kind, par, ids, labels, *, last=False, backward=False,
          mode='soft', tau=0.5, compact=False):
    """单序列；仅在训练路径返回梯度。hard 评估可先选行再算 FFN。"""
    grads = {}

    def ln(x, i):
        return norm(x, par[f'scale{i}'], par[f'shift{i}'])

    def back(dout, cache, i):
        dx, grads[f'scale{i}'], grads[f'shift{i}'] = norm_vjp(dout, cache)
        return dx

    x = par['E'][ids] + position(len(ids), par['E'].shape[1])
    h, ln1 = ln(x, 1)
    v = h @ par['V']
    if kind == 'flash':
        m = flash(v, par['w'])
    elif kind == 'ssm':
        f = sigmoid(h @ par['F'])
        m = recurrent(v, f)
    else:
        q, k = h @ par['Q'], h @ par['K']
        m, weights = attention(q, k, v)
    r = x + m @ par['O']
    u, ln2 = ln(r, 2)
    eta = gate(sigmoid(u @ par['g']), mode, tau) if kind == 'flash' else np.ones((len(ids), 1))
    rows = np.flatnonzero(eta[:, 0]) if compact else np.arange(len(ids))
    z = u[rows] @ par['A']
    e = np.maximum(z, 0)
    branch = e @ par['B']
    y = r.copy()
    y[rows] += eta[rows] * branch
    out, ln3 = ln(y, 3)
    logits = out @ par['W']
    selected = np.array([len(ids)-1]) if last else np.arange(len(ids))
    scores = logits[selected]
    loss = (np.logaddexp.reduce(scores, axis=1) - scores[np.arange(len(selected)), labels[selected]]).mean()
    if not backward:
        return loss, logits

    assert mode == 'soft' and not compact
    assert np.min(np.abs(z)) > 1e-4, '中心差分不能跨越 ReLU 折点'
    dl = np.zeros_like(logits)
    dl[selected] = softmax(scores)
    dl[selected, labels[selected]] -= 1
    dl /= len(selected)
    grads['W'] = out.T @ dl
    dy = back(dl @ par['W'].T, ln3, 3)
    dc, du = dy, np.zeros_like(u)
    if kind == 'flash':
        dc, du, grads['g'] = soft_gate_vjp(dy, u, par['g'], eta, branch)
    grads['B'] = e.T @ dc
    dz = (dc @ par['B'].T) * (z > 0)
    grads['A'] = u.T @ dz
    dr = dy + back(du + dz @ par['A'].T, ln2, 2)
    grads['O'] = m.T @ dr
    dm = dr @ par['O'].T
    dh = np.zeros_like(h)
    if kind == 'flash':
        dv, grads['w'] = flash_vjp(dm, v, par['w'])
    elif kind == 'ssm':
        dv, df = ssm_vjp(dm, v, f, m)
        grads['F'] = h.T @ df
        dh = df @ par['F'].T
    else:
        dq, dk, dv = attention_vjp(dm, q, k, v, weights)
        grads['Q'], grads['K'] = h.T @ dq, h.T @ dk
        dh = dq @ par['Q'].T + dk @ par['K'].T
    grads['V'] = h.T @ dv
    dx = dr + back(dh + dv @ par['V'].T, ln1, 1)
    grads['E'] = np.zeros_like(par['E'])
    np.add.at(grads['E'], ids, dx)
    return loss, grads


def central_difference(loss, matrix, step=1e-6):
    result = np.empty_like(matrix)
    for idx in np.ndindex(matrix.shape):
        value = matrix[idx]
        try:
            matrix[idx] = value + step
            plus = loss()
            matrix[idx] = value - step
            minus = loss()
        finally:
            matrix[idx] = value
        result[idx] = (plus - minus) / (2 * step)
    return result


@pytest.mark.parametrize('kind', MODELS)
@pytest.mark.parametrize('last', [False, True], ids=['all_tokens', 'last_token'])
def test_full_model_gradients(kind, last):
    par = parameters(kind)
    ids = np.array([1, 0, 1, 3, 2])  # 重复 1，未用 4；两类查表梯度都要检查。
    labels = np.array([0, 1, 2, 1, 2])
    loss, grads = model(kind, par, ids, labels, last=last, backward=True)
    assert np.isfinite(loss)
    assert grads.keys() == par.keys()
    assert_array_equal(grads['E'][4], 0)
    for name, matrix in par.items():
        numeric = central_difference(lambda: model(kind, par, ids, labels, last=last)[0], matrix)
        assert np.max(np.abs(numeric)) > 1e-8, f'{name} 的梯度全为零，样本不足以验证该参数'
        assert_allclose(grads[name], numeric, rtol=2e-5, atol=2e-8, err_msg=f'{kind}: {name}')


@pytest.mark.parametrize('kind', MODELS)
def test_no_future_leakage_or_state_reuse(kind):
    par = parameters(kind, d=5)
    tokens, labels = np.array([0, 1, 0, 2, 3, 4]), np.zeros(6, dtype=int)
    _, full = model(kind, par, tokens, labels)
    for length in (1, 2, 4):
        _, prefix = model(kind, par, tokens[:length], labels[:length])
        assert_allclose(full[:length], prefix, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize('mode', ['binary', 'token', 'layer'])
def test_skipping_rows_matches_dense_evaluation(mode):
    par = parameters('flash')
    tokens, labels = np.array([2, 4, 0, 2, 1]), np.zeros(5, dtype=int)
    for tau in (0, 0.5, 1):
        _, dense = model('flash', par, tokens, labels, mode=mode, tau=tau)
        _, sparse = model('flash', par, tokens, labels, mode=mode, tau=tau, compact=True)
        _, prefix = model('flash', par, tokens[:2], labels[:2], mode=mode, tau=tau)
        assert_allclose(sparse, dense, atol=1e-13, rtol=1e-13)
        assert_allclose(prefix, dense[:2], atol=1e-13, rtol=1e-13)


def test_matched_parameter_counts():
    d, width, vocab, classes = 6, 10, 7, 3
    common = d * (vocab + classes + 6)
    expected = common + 2*d*d + 4*d + 2*d*width
    for kind, ff in [('flash', width), ('attention', width+2-d), ('ssm', width+2-d//2)]:
        par = parameters(kind, d, ff, vocab, classes)
        assert sum(p.size for p in par.values()) == expected
