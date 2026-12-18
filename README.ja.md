# MoreL Flash

[![License: MOL v1](https://img.shields.io/badge/license-MOL%20v1-blue.svg)](LICENSE) [![Python](https://img.shields.io/github/languages/top/morel-ai-lab/morel-flash?logo=python&logoColor=white)](code/) [![ROCm](https://img.shields.io/badge/ROCm-supported-red.svg?logo=amd&logoColor=white)](https://github.com/topics/rocm) [![Website](https://img.shields.io/badge/website-morel.run-brightgreen.svg)](https://morel.run) [![GitHub stars](https://img.shields.io/github/stars/morel-ai-lab/morel-flash?style=social)](https://github.com/morel-ai-lab/morel-flash/stargazers)

[English](README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md)

MoreL AI / 墨理AI による、オープンな線形時間言語モデルの研究です。

**Bind, don't attend（結びつけよ、注意するな）。** MoreL Flash は、全層の
半分でフルアテンションをデルタ則（delta-rule）による行列メモリに置き換えます。
各ヘッドが固定サイズの状態を持ち、トークンごとに定数時間で更新され、
学習された減衰ゲーティングによって古い情報を自然に薄れさせます。
KV キャッシュは膨らまず、系列長に対する二乗コストもありません。
10,000 番目のトークンも、10 番目のトークンと同じコストで処理できます。

> **ステータス：** 研究公開段階です。論文と再現用コードは公開していますが、
> 重みと学習データはまだ公開していません。0.3B モデル
> （MoreL Spore Flash）は現在事前学習中です。
> [学習ステータス](#学習ステータス) をご覧ください。

## 主な結果

| ベンチマーク | MoreL Flash | 同規模 Transformer | 備考 |
| --- | --- | --- | --- |
| 合成リコール、T16 / T64 / T128（8 シード） | 全問正解 93.3% / 93.3% / 92.9% | この課題では未測定 | レコード数が増えても性能が平坦 |
| 欠落回答の誤答率（合成） | 約 2.9–3.6% | — | 誰も書き込んでいないキーについて質問した場合 |
| 実テキスト、seq 4096 の val loss | 6.4046 | 6.4029 | ほぼ同点。系列が長いほど Flash が有利 |
| 実テキスト、seq 2048 の val loss | — | — | Flash が約 0.09 劣る |
| 長予算、360 ステップ、val loss | 4.8326、NaN 警告 0 件 | 5.3499（長予算対照、予算条件が異なる） | alpha の下限 0.9 で長予算 NaN を解消 |

実テキストで Transformer を上回ったとは**主張しません**。seq 4096 では
同点、seq 2048 ではまだ劣っています。比較実験の前に定めた受け入れ基準
（実テキストの loss が同規模 Transformer を下回ったらアーキテクチャ完成とする）は、
まだ満たされていません。負の結果を含む全数値は
[docs/results.md](docs/results.md)（英語）にあります。

## アーキテクチャ

- **デルタ則による行列メモリ** — 各ヘッドが行列状態を保持し、生の値ではなく
  *補正量*（残差）を書き込みます。そのため、既存の結びつけの上書きが
  一級の操作として扱えます。
- **alpha 下限 0.9 の減衰ゲーティング** — ヘッドごとに学習された減衰により
  古い内容が薄れていきます。alpha に 0.9 の下限を設けたことが、長予算学習を
  NaN フリーにした決め手でした（beta の上限設定は NaN を遅らせるだけでした）。
- **ハイブリッド構成** — 半分の層はスライディングウィンドウアテンション
  （局所的な構文はウィンドウが得意です）、残り半分はデルタメモリ層です。
- **現在のモデルの規模** — 16 ヘッド、d = 1024、20 層、約 0.3B
  パラメータ、SwiGLU + RMSNorm。
- **計算量** — 系列長に対して状態もトークンごとの更新も O(1) です
  （「線形」とは系列長に対するもので、行列更新自体は O(d²/H) です）。

詳細：[docs/architecture.md](docs/architecture.md)（英語）。

## 学習ステータス

**MoreL Spore Flash 0.3B は現在事前学習中です。** AMD Radeon Cloud の
W7900D（ROCm）上で、約 18k tokens/s で学習しています。

- 予算：2 エポック、4.76B トークン、中国語＋英語データ
- 2026-12-18 時点の進捗：約 1.67B トークン（約 35%）
- 事前学習は**未完了**で、重みは公開していません
- SFT 前の初期サンプルは、簡単な事実質問（例：フランスの首都）に答え、
  短い話題では一貫性を保ちますが、算術はまだ誤ります。この段階では想定内です

設定とチェックポイントの方針：[docs/training.md](docs/training.md)（英語）。

## リポジトリ構成

```
morel-flash/
├── README.md                  # 英語版
├── README.ja.md               # 日本語版（このファイル）
├── README.zh-CN.md            # 簡体字中国語版
├── README.zh-TW.md            # 繁体字中国語版
├── LICENSE                    # MoreL Open License v1 (MOL)
├── CHANGELOG.md
├── CONTRIBUTING.md
├── RESULTS-20261216.md        # 日付付き結果アップデート（NaN 修正）
├── paper/
│   └── morel-flash.md         # 技術レポート
├── docs/                      # ドキュメント（英語）
│   ├── architecture.md        # delta2 の設計詳細
│   ├── results.md             # 負の結果を含む全結果
│   ├── training.md            # 0.3B の学習設定とステータス
│   └── reproduction.md        # このリポジトリのコードの実行方法
└── code/
    ├── requirements.txt
    ├── scripts/               # 数式検証、実験ハーネス、テスト
    └── research/              # 比較実験ランナー、タスク、設定、テスト
```

## クイックスタート / 再現

```bash
pip install -r code/requirements.txt
python code/scripts/verify_math.py
(cd code && python -m research.runner --help)
```

注：比較実験ハーネス（`code/scripts/experiment.py`、
`code/research/runner.py`）には、内部の Rust 製 `burn-lab`
バイナリとコーパスファイルも必要ですが、これらはまだ本リリースに
含まれていません。上記のコマンドで数式の検証とランナーの
インターフェース確認はできますが、比較実験全体の再実行は
このリポジトリだけではまだ再現できません。現在単体で実行できる範囲は
[docs/reproduction.md](docs/reproduction.md)（英語）をご覧ください。

手順、期待される出力、比較実験ランナーのアクション
（`prepare` / `run` / `audit` / `status`）は
[docs/reproduction.md](docs/reproduction.md)（英語）に記載しています。

## ドキュメント

以下のドキュメントは英語です。

- [Architecture](docs/architecture.md) — デルタ則メモリ、減衰ゲーティング、
  alpha 下限、ハイブリッドアテンション、計算量
- [Results](docs/results.md) — 合成リコール、系列長ごとの実テキスト loss、
  NaN 修正、うまくいかなかったこと
- [Training](docs/training.md) — 0.3B の設定、データ、ハードウェア、進捗
- [Reproduction](docs/reproduction.md) — 環境とコマンド
- [Paper](paper/morel-flash.md) — https://morel.run/blog/morel-flash-v1-memory-without-attention にも掲載
- [Results update 2026-12-16](RESULTS-20261216.md)

## 関連プロジェクト

- **SporePiece** — バイトレベルの BPE トークナイザ（32K / 128K）。
  Hugging Face の [morel-ai](https://huggingface.co/morel-ai) で公開中
- **SporeChat** — 中国語–英語の会話データ。同上
- **MoreLFlow** — 手書きの ROCm オペレータを備えた、開発中の Rust 製
  学習／推論フレームワーク（未公開）
- モデルカード：https://huggingface.co/morel-ai/morel-flash ·
  ModelScope：https://www.modelscope.cn/models/morelai/morel-flash ·
  ウェブサイト：https://morel.run

## ロードマップ

- [ ] 0.3B の事前学習を完了する（2 エポック / 4.76B トークン）、その後 SFT
- [ ] seq 2048 における実テキストの残りの差を埋める。seq 8192 の
      Transformer 対照実験を再実行する
- [ ] 合成リコールにおけるフィールド間隔（field-spacing）の課題を解決する
- [ ] CUDA サポート（現在は ROCm 優先）— issue トラッカー参照
- [ ] 事前学習＋SFT が自前のチェックを通過したら重みを公開する

## 引用

```bibtex
@misc{morel-flash-2026,
  title  = {MoreL Flash: Low-Hallucination Linear Memory with Flat Long-Range Recall},
  author = {{MoreL AI}},
  year   = {2026},
  url    = {https://morel.run/blog/morel-flash-v1-memory-without-attention}
}
```

## ライセンス

MoreL Open License v1 (MOL) — [LICENSE](LICENSE) をご覧ください。

質問・共同研究のご相談：hello@morel.run · https://morel.run
