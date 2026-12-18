# MoreL Flash

[![License: MOL v1](https://img.shields.io/badge/license-MOL%20v1-blue.svg)](LICENSE) [![Python](https://img.shields.io/github/languages/top/morel-ai-lab/morel-flash?logo=python&logoColor=white)](code/) [![ROCm](https://img.shields.io/badge/ROCm-supported-red.svg?logo=amd&logoColor=white)](https://github.com/topics/rocm) [![Website](https://img.shields.io/badge/website-morel.run-brightgreen.svg)](https://morel.run) [![GitHub stars](https://img.shields.io/github/stars/morel-ai-lab/morel-flash?style=social)](https://github.com/morel-ai-lab/morel-flash/stargazers)

[English](README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md)

墨理AI 的开源线性时间语言模型研究。

**Bind, don't attend（绑定，而非注意）。** MoreL Flash 把一半层里的
全注意力换成了 delta 规则矩阵记忆：每个头维护一个固定大小的状态，
每个 token 以常数时间更新，并通过可学习的衰减门控让旧信息自然淡出。
没有 KV cache 膨胀，没有序列长度的平方成本——第 10,000 个 token
和第 10 个 token 花费相同。

> **状态：** 研究发布。论文和复现代码已公开；权重和训练数据尚未发布。
> 一个 0.3B 模型（MoreL Spore Flash）正在预训练中，见
> [训练状态](#训练状态)。

## 关键结果

| 基准 | MoreL Flash | 同规格 Transformer | 备注 |
| --- | --- | --- | --- |
| 合成召回，T16 / T64 / T128（8 个种子） | 全对率 93.3% / 93.3% / 92.9% | 未在该任务上测 | 记录数增长时保持平坦 |
| 缺失答案误答率（合成） | 约 2.9–3.6% | — | 问一个从未写入的键 |
| 真实文本，seq 4096 val loss | 6.4046 | 6.4029 | 基本打平；序列越长越有利于 Flash |
| 真实文本，seq 2048 val loss | — | — | Flash 落后约 0.09 |
| 长预算，360 步，val loss | 4.8326，0 次 NaN 警告 | 5.3499（长对照，预算口径不同） | alpha 下限 0.9 解决了长预算 NaN |

我们**不宣称**已在真实文本上超越 Transformer。seq 4096 时打平，
seq 2048 时仍落后。实验前定下的验收规则——真实文本 loss 低于
同规格 Transformer，架构才算定版——尚未达成。包含负结果的完整数字见
[docs/results.md](docs/results.md)（英文）。

## 架构

- **Delta 规则矩阵记忆** — 每个头维护一个矩阵状态，写入的是*修正量*
  （残差）而不是原始值，因此覆盖一个绑定是一等操作。
- **Alpha 下限 0.9 的衰减门控** — 每头可学习的衰减让旧内容淡出；
  把 alpha 下限设为 0.9，是长预算训练不再出现 NaN 的关键
  （压低 beta 只是推迟了 NaN）。
- **混合布局** — 一半层是滑动窗口注意力（局部语法正是窗口擅长的），
  一半层是 delta 记忆层。
- **当前模型规模** — 16 头，d = 1024，20 层，约 0.3B 参数，
  SwiGLU + RMSNorm。
- **复杂度** — 状态大小和每 token 更新相对于序列长度是 O(1)
  （「线性」指序列长度；矩阵更新本身是 O(d²/H)）。

细节：[docs/architecture.md](docs/architecture.md)（英文）。

## 训练状态

**MoreL Spore Flash 0.3B 正在预训练**，跑在 AMD Radeon Cloud 的
W7900D（ROCm）上，约 18k tokens/s：

- 预算：2 个 epoch，4.76B tokens，中英数据
- 截至 2026-12-18 进度：约 1.67B tokens（约 35%）
- 预训练**尚未完成**；未发布权重
- SFT 前的早期样例能回答简单的事实问题（如法国首都），
  短话题保持连贯，但算术仍然错误——这个阶段属预期之内

配置和 checkpoint 策略：[docs/training.md](docs/training.md)（英文）。

## 仓库布局

```
morel-flash/
├── README.md                  # 英文版
├── README.ja.md               # 日语版
├── README.zh-CN.md            # 简体中文版（本文件）
├── README.zh-TW.md            # 繁体中文版
├── LICENSE                    # MoreL Open License v1 (MOL)
├── CHANGELOG.md
├── CONTRIBUTING.md
├── RESULTS-20261216.md        # 带日期的结果更新（NaN 修复）
├── paper/
│   └── morel-flash.md         # 技术报告
├── docs/                      # 文档（英文）
│   ├── architecture.md        # delta2 设计细节
│   ├── results.md             # 完整结果，含负结果
│   ├── training.md            # 0.3B 训练配置与状态
│   └── reproduction.md        # 如何运行本仓库代码
└── code/
    ├── requirements.txt
    ├── scripts/               # 数学验证、实验框架、测试
    └── research/              # 对比实验 runner、任务、配置、测试
```

## 快速开始 / 复现

```bash
pip install -r code/requirements.txt
python code/scripts/verify_math.py
(cd code && python -m research.runner --help)
```

注意：对比实验框架（`code/scripts/experiment.py`、
`code/research/runner.py`）还需要我们内部的 Rust `burn-lab`
二进制和语料文件，它们尚不在本次发布范围内——上面的命令可以
验证数学并查看 runner 接口，但完整的对比实验重跑目前还不能
只靠这个仓库复现。现阶段能独立运行什么，见
[docs/reproduction.md](docs/reproduction.md)（英文）。

分步说明、预期输出，以及对比实验 runner 的动作
（`prepare` / `run` / `audit` / `status`）记录在
[docs/reproduction.md](docs/reproduction.md)（英文）。

## 文档

以下文档为英文。

- [Architecture](docs/architecture.md) — delta 规则记忆、衰减门控、
  alpha 下限、混合注意力、复杂度
- [Results](docs/results.md) — 合成召回、各序列长度的真实文本 loss、
  NaN 修复，以及行不通的尝试
- [Training](docs/training.md) — 0.3B 配置、数据、硬件、进度
- [Reproduction](docs/reproduction.md) — 环境与命令
- [Paper](paper/morel-flash.md) — 另见
  https://morel.run/blog/morel-flash-v1-memory-without-attention
- [Results update 2026-12-16](RESULTS-20261216.md)

## 相关项目

- **SporePiece** — 字节级 BPE 分词器（32K / 128K），在 Hugging Face
  [morel-ai](https://huggingface.co/morel-ai) 下
- **SporeChat** — 中英对话数据，同上
- **MoreLFlow** — 我们开发中的 Rust 训练/推理框架，手写 ROCm 算子
  （尚未公开）
- 模型卡：https://huggingface.co/morel-ai/morel-flash ·
  魔搭：https://www.modelscope.cn/models/morelai/morel-flash ·
  官网：https://morel.run

## 路线图

- [ ] 完成 0.3B 预训练（2 个 epoch / 4.76B tokens），随后 SFT
- [ ] 补上 seq 2048 真实文本的剩余差距；重跑 seq 8192 的
      Transformer 对照
- [ ] 解决合成召回的字段间距（field-spacing）问题
- [ ] CUDA 支持（目前 ROCm 优先）— 见 issue 区
- [ ] 预训练 + SFT 通过我们自己的检查后发布权重

## 引用

```bibtex
@misc{morel-flash-2026,
  title  = {MoreL Flash: Low-Hallucination Linear Memory with Flat Long-Range Recall},
  author = {{MoreL AI}},
  year   = {2026},
  url    = {https://morel.run/blog/morel-flash-v1-memory-without-attention}
}
```

## 许可证

MoreL Open License v1 (MOL) — 见 [LICENSE](LICENSE)。

问题与合作：hello@morel.run · https://morel.run
