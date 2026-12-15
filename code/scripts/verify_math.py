#!/usr/bin/env python3
"""符号 + 数值双重校验，用于和 Rust/Burn 的自动微分结果对照。

用法: ./py-math/bin/python scripts/verify_math.py
输出: 解析梯度、中心差分梯度、相对误差；全部通过时退出码 0。
"""

import numpy as np
import sympy as sp

# ---------- 1) 符号推导 ----------
x, w1, w2, b = sp.symbols("x w1 w2 b")
y = sp.sin(2 * sp.pi * x)
pred = w2 * sp.tanh(w1 * x + b)
loss = (pred - y) ** 2

d_loss_dw1 = sp.simplify(sp.diff(loss, w1))
print("dL/dw1 =", d_loss_dw1)

# ---------- 2) 数值：中心差分 ----------


def loss_np(xv, w1v, w2v, bv):
    return (w2v * np.tanh(w1v * xv + bv) - np.sin(2 * np.pi * xv)) ** 2


def numeric_grad(f, param, eps=1e-6):
    args = list(param)
    plus = list(args)
    minus = list(args)
    plus[0] += eps
    minus[0] -= eps
    return (f(*plus) - f(*minus)) / (2 * eps)


xv = np.array([0.1, 0.3, -0.2])
w1v, w2v, bv = 0.7, -1.3, 0.05
base = loss_np(xv, w1v, w2v, bv).mean()

# 解析梯度（用 sympy 在数值点求值）
f_w1 = sp.lambdify((x, w1, w2, b), d_loss_dw1, "numpy")
analytic = float(np.mean(f_w1(xv, w1v, w2v, bv)))

# 数值梯度：dL/dw1 对每个样本求平均
num = 0.0
eps = 1e-6
for xi in xv:
    lp = loss_np(np.array([xi]), w1v + eps, w2v, bv)[0]
    lm = loss_np(np.array([xi]), w1v - eps, w2v, bv)[0]
    num += (lp - lm) / (2 * eps)
num /= len(xv)

rel = abs(analytic - num) / (abs(num) + 1e-12)
print(f"analytic dL/dw1 = {analytic:.10f}")
print(f"numeric  dL/dw1 = {num:.10f}")
print(f"relative error  = {rel:.2e}")
assert rel < 1e-6, f"符号与数值梯度不一致: rel={rel}"

# ---------- 3) 凸性/收敛性小验证：一维梯度下降 ----------
lr = 0.1
w = 3.0
for _ in range(200):
    w -= lr * 2 * (w - 1.0)  # f(w) = (w-1)^2
print(f"gradient descent -> w = {w:.6f} (期望 1.0)")
assert abs(w - 1.0) < 1e-6

print("MATH OK")
