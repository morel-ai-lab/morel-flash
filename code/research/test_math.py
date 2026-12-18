"""v2 数学验算：不导入训练框架、任务生成器或 v1 的实现。"""

from itertools import product

import numpy as np
import pytest
import sympy as sp
from numpy.testing import assert_allclose, assert_array_equal


# 数组的轴依次为批、时间、通道；切片不会跨样本。
def lag(x, steps):
    if steps == 0:
        return x
    out = np.zeros_like(x)
    out[:, steps:] = x[:, :-steps]
    return out


def delay(k, identity):
    if identity:
        return k
    left, right = np.split(k, 2, axis=-1)
    return np.concatenate((lag(left, 1), lag(right, 2)), axis=-1)


def mix(v, k, q, w, identity):
    _, length, d = v.shape
    if length == 0 or d == 0 or d % 2:
        raise ValueError("需要非空序列和正偶数宽度")
    local = sum(tap * lag(v, j) for j, tap in enumerate(w))
    s = np.cumsum(delay(k, identity) * v, axis=1)
    scale = np.sqrt(np.arange(1, length + 1))[:, None]
    return local + q * s / scale, s


def mix_vjp(v, k, q, w, s, upstream, identity):
    scaled = upstream / np.sqrt(np.arange(1, v.shape[1] + 1))[:, None]
    adj = np.cumsum((scaled * q)[:, ::-1], axis=1)[:, ::-1]
    dq = scaled * s
    dv = adj * delay(k, identity)
    # 时间反转、左补零、再反转等价于 L 的转置，而不是循环移位。
    dk = delay((adj * v)[:, ::-1], identity)[:, ::-1]
    dw = np.zeros_like(w)
    for j, tap in enumerate(w):
        rows = upstream[:, j:]
        stop = rows.shape[1]
        dw[j] = (rows * v[:, :stop]).sum(axis=(0, 1))
        dv[:, :stop] += rows * tap
    return dv, dk, dq, dw


@pytest.mark.parametrize("offset", [0, 1, 2])
def test_symbolic_mixer(offset):
    """独立标量表达式：直接对所有键、查询的激活前输入及值、抽头求导。"""
    length = 4
    v, a, b, g = [sp.symbols(f"{name}:4") for name in "vabg"]
    w = sp.symbols("w:3")
    k = [sp.tanh(x) for x in a]
    q = [sp.tanh(x) for x in b]
    s = [sum(k[i] * v[i + offset] for i in range(t + 1 - offset))
         for t in range(length)]
    local = [sum(w[j] * v[t - j] for j in range(min(3, t + 1)))
             for t in range(length)]
    m = [local[t] + q[t] * s[t] / sp.sqrt(t + 1) for t in range(length)]
    objective = sum(grad * out for grad, out in zip(g, m))
    deriv = [sp.diff(objective, x) for x in v + a + b + w]

    # 先在符号域核对写入和转置边界，不用浮点近似判等。
    adj = [sum(g[t] * q[t] / sp.sqrt(t + 1) for t in range(i, length))
           for i in range(length)]
    dv = [sum(w[j] * g[i + j] for j in range(min(3, length - i)))
          + (adj[i] * k[i - offset] if i >= offset else 0) for i in range(length)]
    da = [adj[i + offset] * v[i + offset] * (1 - k[i] ** 2)
          if i + offset < length else 0 for i in range(length)]
    db = [g[i] * s[i] * (1 - q[i] ** 2) / sp.sqrt(i + 1) for i in range(length)]
    dw = [sum(g[t] * v[t - j] for t in range(j, length)) for j in range(3)]
    for actual, expected in zip(deriv, dv + da + db + dw, strict=True):
        assert sp.expand(actual - expected) == 0

    # 再把独立微分值与批量 NumPy 实现的相应通道对照。
    reference = sp.lambdify(v + a + b + w + g, m + deriv, "numpy")
    values = np.random.default_rng(901 + offset).normal(size=4 * length + 3)
    vv, aa, bb, ww, gg = [np.repeat(x[:, None], 2, axis=1)
                          for x in np.split(values, [4, 8, 12, 15])]
    kk, qq = np.tanh(aa), np.tanh(bb)
    identity = offset == 0
    out, state = mix(vv[None], kk[None], qq[None], ww, identity)
    dv, dk, dq, dw = mix_vjp(vv[None], kk[None], qq[None], ww, state, gg[None], identity)
    rows = np.vstack([out[0], dv[0], dk[0] * (1 - kk**2), dq[0] * (1 - qq**2), dw])
    assert_allclose(rows[:, int(offset == 2)], reference(*values), atol=2e-14, rtol=2e-14)


def explicit(v, k, q, w, identity):
    """逐通道列出所有配对，以显式下三角矩阵计算包含当步的和。"""
    _, length, d = v.shape
    writes = np.zeros_like(v)
    for a in range(d):
        delta = 0 if identity else 1 + int(a >= d // 2)
        for i in range(length - delta):
            writes[:, i + delta, a] = k[:, i, a] * v[:, i + delta, a]
    state = np.tri(length) @ writes
    local = np.zeros_like(v)
    for t in range(length):
        for i in range(max(0, t - 2), t + 1):
            local[:, t] += w[t - i] * v[:, i]
    return local + q * state / np.sqrt(np.arange(1, length + 1))[:, None], state


def stream(v, k, q, w, identity):
    """单序列直接流式读出，延迟版只保留一行半的键。"""
    d = v.shape[1]
    s, prev, older = np.zeros((3, d))
    if not identity:
        last_key, old_tail = np.zeros(d), np.zeros(d // 2)
    for t, (value, key, query) in enumerate(zip(v, k, q, strict=True), 1):
        if identity:
            s += key * value
        else:
            s[:d // 2] += last_key[:d // 2] * value[:d // 2]
            s[d // 2:] += old_tail * value[d // 2:]
            old_tail, last_key = last_key[d // 2:].copy(), key.copy()
        yield w[0] * value + w[1] * prev + w[2] * older + query * s / np.sqrt(t)
        older, prev = prev, value.copy()


@pytest.mark.parametrize("length", [1, 2, 3, 13])
@pytest.mark.parametrize("identity", [False, True])
def test_stream_prefix_and_edges(length, identity):
    rng = np.random.default_rng(121 + length)
    v, k, q, grad = rng.normal(size=(4, 3, length, 6))
    k, q = np.tanh(k), np.tanh(q)
    w = rng.normal(size=(3, 6))
    out, state = mix(v, k, q, w, identity)
    ref, exact_state = explicit(v, k, q, w, identity)
    online = [list(stream(*sample, w, identity)) for sample in zip(v, k, q)]
    assert_allclose(out, ref, atol=1e-14)
    assert_allclose(state, exact_state, atol=1e-14)
    assert_allclose(out, online, atol=1e-14)
    _, dk, dq, dw = mix_vjp(v, k, q, w, state, grad, identity)
    assert_array_equal(dw[length:], 0)
    if not identity:
        for delta, channels in [(1, slice(0, 3)), (2, slice(3, 6))]:
            assert_array_equal(state[:, :delta, channels], 0)
            assert_array_equal(dq[:, :delta, channels], 0)
            assert_array_equal(dk[:, -delta:, channels], 0)
        if length == 1:
            assert_array_equal(out, w[0] * v)


def test_write_pairs_and_identity():
    # 只有旧键和后继值非零，交换键值方向、延迟整个乘积或取错半区都会失败。
    k = np.zeros((1, 4, 2))
    k[0, 0] = [0.5, -0.5]
    v = np.array([[[0., 0.], [2., 4.], [6., 8.], [10., 12.]]])
    args = (v, k, np.ones_like(v), np.zeros((3, 2)))
    _, shifted = mix(*args, False)
    _, same = mix(*args, True)
    assert_array_equal(shifted[0], [[0., 0.], [1., 0.], [1., -4.], [1., -4.]])
    assert_array_equal(same, 0)


def ln(z, gamma, beta):
    centered = z - z.mean(axis=-1, keepdims=True)
    inv = 1 / np.sqrt((centered**2).mean(axis=-1, keepdims=True) + 1e-5)
    hat = inv * centered

    def backward(grad):
        a = grad * gamma
        dz = inv * (a - a.mean(-1, keepdims=True) - hat * (hat * a).mean(-1, keepdims=True))
        return dz, (grad * hat).sum((0, 1)), grad.sum((0, 1))

    return gamma * hat + beta, backward


def sigmoid(x):
    return np.exp(-np.logaddexp(0., -x))


def positions(length, d):
    angle = np.arange(length)[:, None] / 10000. ** (np.arange(0, d, 2) / d)
    return np.stack((np.sin(angle), np.cos(angle)), axis=-1).reshape(length, d)


def parameters():
    rng = np.random.default_rng(218)
    d, hidden, vocab, classes = 4, 6, 6, 5
    shapes = dict(E=(vocab, d), A=(d, hidden), B=(hidden, d), g=(d, 1),
                  W=(d, classes), w=(3, d))
    shapes.update({name: (d, d) for name in "VKQO"})
    p = {name: rng.normal(0, 0.35, size) for name, size in shapes.items()}
    for i in (1, 2, 3):
        p[f"gamma{i}"] = rng.normal(1., 0.2, d)
        p[f"beta{i}"] = rng.normal(0., 0.2, d)
    return p


def block(x, p, identity):
    """一层及头；反传闭包仅保留当前调用的中间量，不依赖自动微分。"""
    h, back1 = ln(x, p["gamma1"], p["beta1"])
    v, k, q = h @ p["V"], np.tanh(h @ p["K"]), np.tanh(h @ p["Q"])
    m, s = mix(v, k, q, p["w"], identity)
    r = x + m @ p["O"]
    u, back2 = ln(r, p["gamma2"], p["beta2"])
    gate = sigmoid(u @ p["g"])
    f = u @ p["A"]
    e = np.maximum(f, 0)
    c = e @ p["B"]
    o, back3 = ln(r + gate * c, p["gamma3"], p["beta3"])

    def backward(dl):
        def weight(a, b):
            return np.einsum("bti,btj->ij", a, b)

        dp = {"W": weight(o, dl)}
        dy, dp["gamma3"], dp["beta3"] = back3(dl @ p["W"].T)
        dc = dy * gate
        dgate = (dy * c).sum(-1, keepdims=True) * gate * (1 - gate)
        df = (dc @ p["B"].T) * (f > 0)
        dp["B"], dp["A"], dp["g"] = weight(e, dc), weight(u, df), weight(u, dgate)
        du = df @ p["A"].T + dgate @ p["g"].T
        dres, dp["gamma2"], dp["beta2"] = back2(du)
        dr = dy + dres
        dp["O"] = weight(m, dr)
        dv, dk, dq, dp["w"] = mix_vjp(v, k, q, p["w"], s, dr @ p["O"].T, identity)
        da, db = dk * (1 - k**2), dq * (1 - q**2)
        dp["V"], dp["K"], dp["Q"] = weight(h, dv), weight(h, da), weight(h, db)
        dh = dv @ p["V"].T + da @ p["K"].T + db @ p["Q"].T
        dx, dp["gamma1"], dp["beta1"] = back1(dh)
        return dr + dx, dp

    return o @ p["W"], backward, f


def cross_entropy(logits, labels, last_only):
    idx = np.s_[:, -1:] if last_only else np.s_[:, :]
    scores = logits[idx]
    scores = scores - scores.max(-1, keepdims=True)
    targets = np.eye(scores.shape[-1])[labels[idx]]
    total = np.exp(scores).sum(-1, keepdims=True)
    loss = (np.log(total[..., 0]) - (scores * targets).sum(-1)).mean()
    dl = np.zeros_like(logits)
    dl[idx] = (np.exp(scores) / total - targets) / labels[idx].size
    return loss, dl


@pytest.mark.parametrize("identity", [False, True])
@pytest.mark.parametrize("last_only", [False, True])
def test_full_parameter_gradients(identity, last_only):
    ids = np.array([[1, 0, 2, 1], [2, 3, 1, 4]])  # 重复、跨样本重复、未用 ID 5
    labels = np.array([[0, 2, 1, 4], [3, 1, 4, 2]])
    p = parameters()
    pos = positions(ids.shape[1], p["E"].shape[1])
    logits, backward, f = block(p["E"][ids] + pos, p, identity)
    _, dl = cross_entropy(logits, labels, last_only)
    dx, dp = backward(dl)
    dp["E"] = np.zeros_like(p["E"])
    np.add.at(dp["E"], ids, dx)
    assert_array_equal(dp["E"][5], 0)
    assert dp.keys() == p.keys()
    assert np.min(np.abs(f)) > 1e-5

    def evaluate():
        scores, _, perturbed = block(p["E"][ids] + pos, p, identity)
        assert np.all((f > 0) == (perturbed > 0)), "差分跨过 ReLU 折点"
        return cross_entropy(scores, labels, last_only)[0]

    step = 1e-6
    for name, arr in p.items():
        numerical = np.empty_like(arr)
        for index in np.ndindex(arr.shape):
            base = arr[index]
            arr[index] = base + step
            plus = evaluate()
            arr[index] = base - step
            minus = evaluate()
            arr[index] = base
            numerical[index] = (plus - minus) / (2 * step)
        assert_allclose(dp[name], numerical, atol=2e-8, rtol=2e-6, err_msg=name)


@pytest.mark.parametrize("identity", [False, True])
def test_prefix_and_batch_causality(identity):
    rng = np.random.default_rng(201)
    p = parameters()
    x = rng.normal(size=(2, 7, 4)) + positions(7, 4)
    logits, backward, _ = block(x, p, identity)
    for end in (1, 2, 4, 7):
        changed = rng.normal(size=x.shape)
        changed[0, :end] = x[0, :end]
        assert_allclose(block(changed, p, identity)[0][0, :end], logits[0, :end], atol=1e-14)
        assert_allclose(block(x[:1, :end], p, identity)[0][0], logits[0, :end], atol=1e-14)
        upstream = np.zeros_like(logits)
        upstream[0, end - 1] = rng.normal(size=logits.shape[-1])
        dx, _ = backward(upstream)
        assert_array_equal(dx[0, end:], 0)
        assert_array_equal(dx[1], 0)


def test_field_swap_and_gap():
    # 两条记录只互换值符号，且只有首键带键特征。字段距离从 1、2 变为 2、3。
    w = np.zeros((3, 2))
    for gap in (0, 1):
        v = np.zeros((2, 12, 2))
        v[:, 1 + gap] = [[2., 2.], [6., 6.]]
        v[:, 2 + gap] = 4.
        v[:, 4 + 2 * gap] = [[6., 6.], [2., 2.]]
        k = np.zeros_like(v)
        k[:, 0] = 0.5
        q = np.full_like(v, 0.5)
        _, same = mix(v, k, q, w, True)
        _, delayed = mix(v, k, q, w, False)
        assert_array_equal(same[0, -1], same[1, -1])
        assert_array_equal(delayed[:, -1], [[0., 1.], [0., 3.]] if gap else [[1., 2.], [3., 2.]])


@pytest.mark.parametrize("identity", [False, True])
def test_unpositioned_collision(identity):
    # 相同末三项和一、二步配对计数，未加入固定位置项。
    ids = np.array([[0, 0, 1, 0, 0, 2, 0, 0, 0], [0, 0, 2, 0, 0, 1, 0, 0, 0]])
    p = parameters()
    scores, _, _ = block(p["E"][ids], p, identity)
    assert_allclose(scores[0, -1], scores[1, -1], atol=1e-14, rtol=1e-14)


@pytest.mark.parametrize("identity", [False, True])
def test_growth_and_second_moments(identity):
    # 穷举符号而非抽样估计：独立符号与整条共用一个符号均有零均值。
    length = 7
    iid = np.array(list(product((-1., 1.), repeat=length)))
    shared = np.array([[-1.] * length, [1.] * length])
    t = np.arange(1, length + 1)[:, None]
    counts = np.maximum(t - ([0, 0] if identity else [1, 2]), 0)
    for signs, power in [(iid, 1), (shared, 2)]:
        v = np.repeat(signs[:, :, None], 2, axis=-1)
        half = np.full_like(v, 0.5)
        out, state = mix(v, half, half, np.zeros((3, 2)), identity)
        assert_allclose(state.mean(axis=0), 0., atol=1e-14)
        assert_allclose((out**2).mean(axis=0), counts**power / (16 * t), atol=1e-14)
    assert_allclose(out[-1], counts / (4 * np.sqrt(t)), atol=1e-14)
    # 同一常量输入的 v1 两尺度远程项，不含局部三抽头。
    v1 = 1 - (0.5**t + (15 / 16)**t) / 2
    assert v1[0, 0] == 9 / 32
    assert np.all((v1 >= 0) & (v1 <= 1))


def test_numerical_boundaries():
    for shape in ((2, 0, 4), (1, 3, 3)):
        x = np.zeros(shape)
        with pytest.raises(ValueError):
            mix(x, x, x, np.zeros((3, shape[-1])), False)
    constant = np.full((1, 1, 4), 7.)
    normalized, backward = ln(constant, np.ones(4), np.zeros(4))
    assert_array_equal(normalized, 0.)
    grad = np.array([[[1., -1., 0., 0.]]])
    assert_allclose(backward(grad)[0], grad / np.sqrt(1e-5))
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        extreme = np.array([[[-1000., 0., 1000.]]])
        assert_array_equal(sigmoid(extreme)[0, 0], [0., 0.5, 1.])
        assert_array_equal(np.tanh(extreme)[0, 0], [-1., 0., 1.])
        loss, dl = cross_entropy(extreme, np.array([[0]]), False)
        assert loss == 2000.
        assert_array_equal(dl[0, 0], [-1., 0., 1.])
    writes = np.array([2**24, 1, -(2**24)], dtype=np.float32)
    assert np.cumsum(writes)[-1] == 0
    assert np.cumsum(writes, dtype=np.float64)[-1] == 1
