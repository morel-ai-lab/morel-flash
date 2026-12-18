# MoreL Flash

[![License: MOL v1](https://img.shields.io/badge/license-MOL%20v1-blue.svg)](LICENSE) [![Python](https://img.shields.io/github/languages/top/morel-ai-lab/morel-flash?logo=python&logoColor=white)](code/) [![ROCm](https://img.shields.io/badge/ROCm-supported-red.svg?logo=amd&logoColor=white)](https://github.com/topics/rocm) [![Website](https://img.shields.io/badge/website-morel.run-brightgreen.svg)](https://morel.run) [![GitHub stars](https://img.shields.io/github/stars/morel-ai-lab/morel-flash?style=social)](https://github.com/morel-ai-lab/morel-flash/stargazers)

[English](README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md)

墨理AI 的開源線性時間語言模型研究。

**Bind, don't attend（綁定，而非注意）。** MoreL Flash 把一半層裡的
完整注意力換成了 delta 規則矩陣記憶：每個頭維護一個固定大小的狀態，
每個 token 以常數時間更新，並透過可學習的衰減閘門讓舊資訊自然淡出。
沒有 KV cache 膨脹，沒有序列長度的平方成本——第 10,000 個 token
和第 10 個 token 花費相同。

> **狀態：** 研究發布。論文與重現程式碼已公開；權重與訓練資料尚未發布。
> 一個 0.3B 模型（MoreL Spore Flash）正在預訓練中，見
> [訓練狀態](#訓練狀態)。

## 關鍵結果

| 基準 | MoreL Flash | 同規格 Transformer | 備註 |
| --- | --- | --- | --- |
| 合成召回，T16 / T64 / T128（8 個種子） | 全對率 93.3% / 93.3% / 92.9% | 未在此任務上測量 | 紀錄數成長時保持平坦 |
| 缺失答案誤答率（合成） | 約 2.9–3.6% | — | 詢問一個從未寫入的鍵 |
| 真實文本，seq 4096 val loss | 6.4046 | 6.4029 | 基本打平；序列越長越有利於 Flash |
| 真實文本，seq 2048 val loss | — | — | Flash 落後約 0.09 |
| 長預算，360 步，val loss | 4.8326，0 次 NaN 警告 | 5.3499（長對照，預算口徑不同） | alpha 下限 0.9 解決了長預算 NaN |

我們**不宣稱**已在真實文本上超越 Transformer。seq 4096 時打平，
seq 2048 時仍落後。實驗前訂下的驗收規則——真實文本 loss 低於
同規格 Transformer，架構才算定版——尚未達成。包含負結果的完整數字見
[docs/results.md](docs/results.md)（英文）。

## 架構

- **Delta 規則矩陣記憶** — 每個頭維護一個矩陣狀態，寫入的是*修正量*
  （殘差）而非原始值，因此覆寫一個綁定是一等操作。
- **Alpha 下限 0.9 的衰減閘門** — 每個頭可學習的衰減讓舊內容淡出；
  把 alpha 下限設為 0.9，是長預算訓練不再出現 NaN 的關鍵
  （壓低 beta 只是延遲了 NaN）。
- **混合布局** — 一半層是滑動視窗注意力（局部語法正是視窗擅長的），
  一半層是 delta 記憶層。
- **目前模型規模** — 16 個頭，d = 1024，20 層，約 0.3B 參數，
  SwiGLU + RMSNorm。
- **複雜度** — 狀態大小與每 token 更新相對於序列長度是 O(1)
  （「線性」指序列長度；矩陣更新本身是 O(d²/H)）。

細節：[docs/architecture.md](docs/architecture.md)（英文）。

## 訓練狀態

**MoreL Spore Flash 0.3B 正在預訓練**，跑在 AMD Radeon Cloud 的
W7900D（ROCm）上，約 18k tokens/s：

- 預算：2 個 epoch，4.76B tokens，中英資料
- 截至 2026-12-18 進度：約 1.67B tokens（約 35%）
- 預訓練**尚未完成**；未發布權重
- SFT 前的早期範例能回答簡單的事實問題（如法國首都），
  短話題保持連貫，但算術仍然錯誤——這個階段屬預期之內

設定與 checkpoint 策略：[docs/training.md](docs/training.md)（英文）。

## 儲存庫布局

```
morel-flash/
├── README.md                  # 英文版
├── README.ja.md               # 日文版
├── README.zh-CN.md            # 簡體中文版
├── README.zh-TW.md            # 繁體中文版（本檔案）
├── LICENSE                    # MoreL Open License v1 (MOL)
├── CHANGELOG.md
├── CONTRIBUTING.md
├── RESULTS-20261216.md        # 帶日期的結果更新（NaN 修復）
├── paper/
│   └── morel-flash.md         # 技術報告
├── docs/                      # 文件（英文）
│   ├── architecture.md        # delta2 設計細節
│   ├── results.md             # 完整結果，含負結果
│   ├── training.md            # 0.3B 訓練設定與狀態
│   └── reproduction.md        # 如何執行本儲存庫程式碼
└── code/
    ├── requirements.txt
    ├── scripts/               # 數學驗證、實驗框架、測試
    └── research/              # 對比實驗 runner、任務、設定、測試
```

## 快速開始 / 重現

```bash
pip install -r code/requirements.txt
python code/scripts/verify_math.py
(cd code && python -m research.runner --help)
```

注意：對比實驗框架（`code/scripts/experiment.py`、
`code/research/runner.py`）還需要我們內部的 Rust `burn-lab`
執行檔與語料檔案，它們尚不在本次發布範圍內——上面的指令可以
驗證數學並查看 runner 介面，但完整的對比實驗重跑目前還不能
只靠這個儲存庫重現。現階段能獨立執行什麼，見
[docs/reproduction.md](docs/reproduction.md)（英文）。

分步說明、預期輸出，以及對比實驗 runner 的動作
（`prepare` / `run` / `audit` / `status`）記錄在
[docs/reproduction.md](docs/reproduction.md)（英文）。

## 文件

以下文件為英文。

- [Architecture](docs/architecture.md) — delta 規則記憶、衰減閘門、
  alpha 下限、混合注意力、複雜度
- [Results](docs/results.md) — 合成召回、各序列長度的真實文本 loss、
  NaN 修復，以及行不通的嘗試
- [Training](docs/training.md) — 0.3B 設定、資料、硬體、進度
- [Reproduction](docs/reproduction.md) — 環境與指令
- [Paper](paper/morel-flash.md) — 另見
  https://morel.run/blog/morel-flash-v1-memory-without-attention
- [Results update 2026-12-16](RESULTS-20261216.md)

## 相關專案

- **SporePiece** — 位元組層級 BPE 分詞器（32K / 128K），在 Hugging Face
  [morel-ai](https://huggingface.co/morel-ai) 之下
- **SporeChat** — 中英對話資料，同上
- **MoreLFlow** — 我們開發中的 Rust 訓練／推論框架，手寫 ROCm 運算子
  （尚未公開）
- 模型卡：https://huggingface.co/morel-ai/morel-flash ·
  魔搭：https://www.modelscope.cn/models/morelai/morel-flash ·
  官網：https://morel.run

## 路線圖

- [ ] 完成 0.3B 預訓練（2 個 epoch / 4.76B tokens），隨後 SFT
- [ ] 補上 seq 2048 真實文本的剩餘差距；重跑 seq 8192 的
      Transformer 對照
- [ ] 解決合成召回的欄位間距（field-spacing）問題
- [ ] CUDA 支援（目前 ROCm 優先）— 見 issue 區
- [ ] 預訓練 + SFT 通過我們自己的檢查後發布權重

## 引用

```bibtex
@misc{morel-flash-2026,
  title  = {MoreL Flash: Low-Hallucination Linear Memory with Flat Long-Range Recall},
  author = {{MoreL AI}},
  year   = {2026},
  url    = {https://morel.run/blog/morel-flash-v1-memory-without-attention}
}
```

## 授權

MoreL Open License v1 (MOL) — 見 [LICENSE](LICENSE)。

問題與合作：hello@morel.run · https://morel.run
