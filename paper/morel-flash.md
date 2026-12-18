# MoreL Flash: Low-Hallucination Linear Memory with Flat Long-Range Recall

Simalth Wang — MoreL AI (hello@morel.run)
December 2026. Revised technical report. The earlier latch–matrix version lived at this same address; some of its synthetic results are still true, some of its conclusions we no longer believe. This replaces it.

## Abstract, sort of

Here's the thing we kept running into. A memory can remember far back. It can update in constant time. It can refuse to invent an answer when you ask about a key nobody wrote. Getting all three at once? That took longer than I'd like to admit.

Flash is where we are now. Synthetic records: about 93% all-correct, and — this is the part I check first every time — it barely moves whether there are 16 records or 64 or 128. 93.3, 93.3, 92.9. Missing keys get answered wrongly ~3.6% of the time. No KV cache, state size fixed, token 10,000 costs what token 10 costs. (Width is another story. The matrix update is $O(d^2/H)$. "Linear" is about sequence length only. People keep quoting us wrong on this, so, there it is again.)

Mechanism in one breath: matrix state per head, delta-rule writes (store the correction, not the value), learned decay so old stuff can fade, and half the layers are still sliding-window attention because local syntax is what windows do well and fighting that was pointless. Real text at step 90: loss 6.56. Transformer, same budget: 6.45. Gap 0.11. Not closed. We're not going to pretend otherwise in the abstract and then confess it in section 7 — well, section 7 says it too.

Also out alongside this: SporePiece v2 (byte-level BPE, 131,072 tokens, 29 languages) and SporeChat v1 (800 Chinese–English conversations, English thinking traces). Hugging Face, MoreL Open License.

Keywords: linear-time language models; delta rule; gated decay; hybrid attention; associative memory; missing-key refusal; open research

## 1. We stopped a training run in the middle. On purpose.

290.7M parameters. That was the model. We were pretraining it — delayed key binding, selective writing, a latch on a matrix state, the design from the first report — and loss was going down, checkpoints were piling up on disk, everything looked like progress.

It wasn't, quite. We'd never actually checked if that skeleton was the best thing we could build on ordinary text. Not once. We just... started training it. Sequencing error, mine.

So in December we killed it mid-run. Step 660, loss 5.72, roughly 173M tokens seen. Checkpoints backed up first — that part, at least, we did properly. Then instead of scaling a guess we built a bake-off: same skeleton, same data order, same step budget, one change at a time, Transformer in the same harness as the number to beat.

And we wrote the acceptance rule down *before* any arm ran, because rules written afterwards bend. I know how this goes. Rule: real-text loss beats the Transformer's (lower is better), then we call the architecture finished and go back to training something bigger. As of this revision it has not beaten it. Keep that sentence in mind for everything below. Seriously.

## 2. How it works now

### Write the correction

Per head, a matrix state $S$. Token gives you $k$, $v$, $q$, and a write strength $\beta$. Writing: read what the key already retrieves ($S^\top k$), take the residual $v - S^\top k$, put only that residual into the state, scaled by $\beta$, added on top. Reading is contracting $q$ against $S$. Done. State at token ten, state at token ten thousand — same size, same update cost. Training chunks the recurrence and solves within-chunk dependencies as a triangular system, same family of trick as DeltaNet [6].

The normalisation thing. God. Earlier versions divided the readout by a function of how much had been written, and that had genuinely helped back when the state was an accumulator. On a delta state? Wrong scale entirely. The state stores corrections now, not a pile of raw values, and shrinking the readout by write count just starves it. Taking the division out — residual write-back, no length normalisation — turned the delta family from mediocre into the clear synthetic winner. Normalisation that's right for accumulation is wrong for correction. Obvious in hindsight. It was not obvious at 2 a.m. staring at a flat loss curve. We learned it by running both ways, which is the expensive way to learn anything.

### Decay, or: forgetting on purpose

A state that never forgets starts arguing with itself. So there's a learned decay $\alpha$ scaling the state down before each write; old bindings lose weight unless refreshed. Gated-delta idea, from the literature [7].

Results split cleanly in two and I'll give both halves. Synthetic recall: decay hurt. Records that must come back verbatim don't benefit from fading — obvious, again, afterwards. Real text: decay was the only single change that helped at all. Language isn't a record table; most of what was written a thousand tokens ago should be allowed to go quiet. Same mechanism. Liability in one distribution, asset in the other. That's the whole story, there's no cleverer version.

### Half attention. Yes, half.

Half the layers sliding-window attention, half linear state. Not purity, we don't sell it as purity. Windows handle local syntax. The state handles long-range binding. Raising attention share from a quarter to a half helped on its own; decay helped on its own; together, best real-text number we have. Bigger hybrids exist [9, 10, 12]. Ours is a small controlled instance of the same compromise, except we measured each piece instead of assuming it. That measuring-each-piece part is basically the entire methodology of this report, for better or worse.

## 3. Synthetic: the curve refuses to slope

Task, unchanged in spirit: sequences of records, key plus two fields, queries for both fields, plus probes where the key was never written and the only correct answer is NONE. Eight seeds. Formal grid. Criteria fixed before running anything (see above, re: rules bending).

Delta family won. Not close. 93.3% at 16 records, 93.3% at 64, 92.9% at 128 — eight times the load, same score. Plain matrix state without delta correction, same size state, fell apart: 88.9%, 41.4%, 32.6%. That contrast is the cleanest evidence we have that correction does the work, not capacity. One rewrites what a key holds. The other piles new values on old ones and hopes. Paired across seeds, delta beat plain matrix by ~52 points at 64 records, ~60 at 128.

Refusal: missing-key probes answered wrongly ~3.6%, vs 4.9% plain matrix, 21.4% for the old latch. We track forgetting and inventing separately, deliberately. A memory that fabricates a value for an absent key is worse than one that loses things — if you only remember one design opinion from this report, that one's ours. We have not run the Transformer on this refusal probe. So we claim nothing over it there. Nothing.

Weakness that survived every arm: spacing. Separate fields by wider gaps than training used and accuracy drops, every configuration. Latch didn't fix it. Decay didn't. Convolution didn't. Oldest open problem in the project. Still open. I wish I had a better sentence for that but I don't.

## 4. Real text, step 90, no spin

Acceptance test is LM loss vs Transformer at equal budget, read at step 90. Leaderboard, best first, but honestly the narrative version matters more: Transformer 6.45. Decay + half sliding-window attention 6.56. Decay alone 6.60. Decay+convolution 6.61. Earlier quarter-attention hybrid 6.67–6.69. Convolution alone 6.71. Delta family without decay 6.84–6.97. Old latch 7.08, last, where it belongs now.

| Arm (step 90) | Loss |
|---|---|
| Transformer | 6.45 |
| Decay + half attention | 6.56 |
| Decay alone | 6.60 |
| Decay + convolution | 6.61 |
| Convolution alone | 6.71 |
| Quarter-attention hybrid | 6.67–6.69 |
| Delta, no decay | 6.84–6.97 |
| Latch (previous report) | 7.08 |

Decay is real. Alone it pulled loss from the high 6.6s to 6.60 and nothing else single moved the needle at all. Gains stack when they attack different problems — decay handles stale state, attention share handles local structure, together 6.56.

Negative results, which matter as much to us, maybe more: short convolution on projections (a staple of gated linear models) added nothing here. Output normalisation, nothing. Per-head write strengths, nothing. Publishing those arms anyway. The next small lab shouldn't burn GPU hours rediscovering them. We've burned enough for everyone.

Learning rate. Slightly embarrassing. Arms at $6\times10^{-4}$ beat identical arms at $3\times10^{-4}$ consistently, meaning some earlier comparisons understated the delta family. Tune one side of a bake-off and not the other and you're measuring the tuner. Yeah.

Longer budgets muddy everything, both directions. One decay arm past standard budget hit 6.46 near step 100 — within a hundredth of Transformer's step-90 mark, but not at equal steps, so not a win we can bank, and we won't present it as one. Past that: NaNs. Gradient NaNs, frequently, updates skipped. Best guess is saturation — decay and write strengths creep toward their limits, triangular solve inside each chunk goes ill-conditioned, gradients blow up through it. Fix being tested caps both: $\beta$ at 0.99, $\alpha$ at 0.999. Stabilised gated-delta arm queued, plus tuning around the champion (lr up, lr down, stronger initial decay). Until something crosses 6.45 at equal budget: candidate. Not conclusion.

Speed, though. State doesn't grow, each inference step constant-time, total linear in sequence length vs attention's growing cache — longer context, bigger gap, structurally. Current implementation, unoptimised and we mean that: champion arm trains ~17.6K tokens/sec, earlier same-skeleton runs ~24K. Kernel work still ahead. Treat as floors.

## 5. SporePiece v2, and the three OOMs

v1 was for a bilingual 0.3B model: 32,768 tokens, English+Chinese, frankly weak on code and digits. v2 targets 6–8B-class and more languages. Byte-level BPE, 131,072 tokens, from scratch, no borrowed merges, 29 languages from FineWeb-2 and FineWeb-Edu plus a synthetic supplement for symbols, emoji sequences, rare scripts. Byte-level = no unknown token, any Unicode round-trips losslessly (checked: mixed Chinese–English, code, emoji). Digits split into short groups. 160 low-id special tokens: dialogue roles, thinking/verification markers, tool calls, agent and memory records, fill-in-the-middle, modality placeholders, one language tag per language.

Training nearly didn't happen. Full-corpus BPE at this vocab size is a memory problem before it's a compute problem. Three attempts died with resident memory passing ~49GB on a 58GB instance. I watched the third one climb and just sat there. What finally finished: higher minimum merge frequency, deterministic half-sample of the corpus, peak ~35GB. Compromise, we know it — merges below the frequency floor aren't there, full-corpus retrain on bigger memory is future work. But the artifact is real, loads, public: [huggingface.co/morel-ai/sporepiece-v2](https://huggingface.co/morel-ai/sporepiece-v2). 308-character Chinese product description → 179 tokens, ~1.7 chars/token. Illustration, not benchmark. We still owe a proper fertility comparison across all 29 languages and would rather say that than invent a table.

Adopting it? 131,072 vocab at width 1024 is ~134M embedding parameters. Tie embeddings. This tokenizer belongs to width-2048-and-up models.

## 6. SporeChat v1: small, on purpose

800 conversations. 400 Chinese, 400 English, 32 topics, varied backgrounds/difficulties/lengths. Small set done properly over large set done carelessly — that was the decision. Every assistant reply opens with thinking in English (reasoning language fixed even when conversation isn't), then answers in user's language without mixing, proper names aside. Ask who it is: MoreL, built by MoreL AI, on MoreL Flash. Every time.

QC mechanical where mechanical was possible. Exact dupes out by hash. Near-dupes screened by 4-gram Jaccard; closest pair 0.267 vs 0.55 rejection line. Language purity checked every row. 34 candidates rejected (language mismatch, length, duplication, quota). What we did not do: read all 800 by hand, or judge-model scoring. Dataset card says so. 800 rows won't post-train a model alone; they're a format seed and style reference, at [huggingface.co/datasets/morel-ai/SporeChat](https://huggingface.co/datasets/morel-ai/SporeChat) for inspection, criticism, extension. Criticism welcome, genuinely.

## 7. Scope. Open items. The unflattering paragraph.

Step-90 readings. One data mix. One model size. Gap 0.11 (6.56 vs 6.45), tuning and stabilised longer-budget arms queued. Synthetic recall uses a fixed record grammar; wider-than-trained spacing is next robustness target; seed variance is material, hence seed counts travel with means. Tokenizer compromise and dataset's lack of full human review stated in their sections, not buried. No trained MoreL model exists that anyone can judge for chat quality. We chose architecture search first. Leaderboard above is what that search produced. That's it, that's the scope.

## 8. Next, in order

Stabilise gated-delta so long budgets stop NaN-ing. Tune around champion. Run Transformer at same longer budget, comparison stays honest. Cross 6.45 at equal budget or report we couldn't. Only then resume pretraining at scale, on SporePiece v2, SporeChat format waiting for post-training. Spacing problem and full-corpus tokenizer retrain stay on list, behind all that. Queue is short. Order matters.

## 9. License, links

MoreL Flash, SporePiece, SporeChat under **MoreL Open License (MOL) v1**: MIT core — use, copy, modify, distribute, sell — plus two additions. Derivatives state "Built with MoreL" and link morel.run. Names MoreL / MoreL AI / MoreL Flash may not endorse derivatives without written permission. No field-of-use restrictions, no registration, no fee.

Tokenizer: [huggingface.co/morel-ai/sporepiece-v2](https://huggingface.co/morel-ai/sporepiece-v2). Dataset: [huggingface.co/datasets/morel-ai/SporeChat](https://huggingface.co/datasets/morel-ai/SporeChat). Dashboard: [train.morel.run](https://train.morel.run). Community: MoreL AI Discord, invitation by email. Correspondence: hello@morel.run.

## References

1. Vaswani, A. et al. Attention Is All You Need. *NeurIPS*, 2017.
2. Katharopoulos, A., Vyas, A., Pappas, N., & Fleuret, F. Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention. *ICML*, 2020. arXiv:2006.16236.
3. Sun, Y. et al. Retentive Network: A Successor to Transformer for Large Language Models. arXiv:2307.08621, 2023.
4. Gu, A. & Dao, T. Mamba: Linear-Time Sequence Modeling with Selective State Spaces. arXiv:2312.00752, 2023.
5. Dao, T. & Gu, A. Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality. *ICML*, 2024. arXiv:2405.21060.
6. Yang, S., Wang, B., Zhang, Y., Shen, Y., & Kim, Y. Parallelizing Linear Transformers with the Delta Rule over Sequence Length. *NeurIPS*, 2024. arXiv:2406.06484.
7. Yang, S., Kautz, J., & Hatamizadeh, A. Gated Delta Networks: Improving Mamba2 with Delta Rule. *ICLR*, 2025. arXiv:2412.06464.
8. Peng, B. et al. Eagle and Finch: RWKV with Matrix-Valued States and Dynamic Recurrence. *COLM*, 2024. arXiv:2404.05892.
9. Lieber, O. et al. Jamba: A Hybrid Transformer-Mamba Language Model. arXiv:2403.19887, 2024.
10. Dong, X. et al. Hymba: A Hybrid-head Architecture for Small Language Models. *ICLR*, 2025. arXiv:2411.13676.
11. Behrouz, A., Zhong, P., & Mirrokni, V. Titans: Learning to Memorize at Test Time. arXiv:2501.00663, 2025.
12. MiniMax Team. MiniMax-01: Scaling Foundation Models with Lightning Attention. arXiv:2501.08313, 2025.
13. Peng, B. et al. RWKV-7 "Goose" with Expressive Dynamic State Evolution. arXiv:2503.14456, 2025.
14. Arora, S. et al. Zoology: Measuring and Improving Recall in Efficient Language Models. *ICLR*, 2024. arXiv:2312.04927.
15. Hsieh, C.-P. et al. RULER: What's the Real Context Size of Your Long-Context Language Models? *COLM*, 2024. arXiv:2404.06654.
16. Liu, N. F. et al. Lost in the Middle: How Language Models Use Long Contexts. *TACL*, 2024. arXiv:2307.03172.
17. Li, J. et al. HaluEval: A Large-Scale Hallucination Evaluation Benchmark for Large Language Models. *EMNLP*, 2023. arXiv:2305.11747.
18. Lin, S. et al. TruthfulQA: Measuring How Models Mimic Human Falsehoods. *ACL*, 2022. arXiv:2109.07958.
19. Penedo, G. et al. The FineWeb Datasets. arXiv:2406.17557, 2024.
20. Sennrich, R., Haddow, B., & Birch, A. Neural Machine Translation of Rare Words with Subword Units. *ACL*, 2016.
