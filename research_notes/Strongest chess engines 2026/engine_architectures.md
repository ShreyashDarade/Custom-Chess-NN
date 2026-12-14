# How the Top Chess Engines Work Internally (state as of 2026-12-13)

Scope: Stockfish (alpha-beta/PVS search + NNUE eval), Leela Chess Zero (MCTS/PUCT + transformer policy/value nets), brief notes on Torch, Berserk, Obsidian, Caissa, PlentyChess, Dragon/Komodo, and Maia/Maia-2. Written for a developer building a neural chess trainer: for each engine, what is neural and what is search.

Quick mental model:
- **Stockfish and nearly all top CPU engines:** classical, hand-written alpha-beta search (PVS) that visits tens of millions of nodes per second. A *small, shallow, integer-quantized* neural net (NNUE) evaluates the leaf positions. The net is neural, the search is not.
- **Lc0:** an AlphaZero-style MCTS/PUCT search that visits only thousands to tens of thousands of nodes per second. A *large* transformer (~191M params for BT4) supplies both a move-probability prior (policy) and a WDL evaluation (value). Both net heads are neural, and the tree search is a classical algorithm guided by them.
- **Maia/Maia-2:** a policy network trained on human games to predict human moves, typically used with little or no search.

---

## 1. Is Stockfish a neural network? What is its current (2025–2026) evaluation?

### Takeaway
Stockfish is **not** "a neural network". It is a classical alpha-beta search engine whose *evaluation function* has been a neural network (NNUE) since 2020, and has been exclusively neural since the hand-crafted eval was removed (shipped in Stockfish 16.1, Feb 2024; chessprogramming.org dates the removal to "Stockfish 16, 2023"). The net is a wide, sparse, incrementally updated first layer (feature transformer) followed by a tiny MLP, quantized to int16/int8 for fast CPU SIMD inference. As of the latest release (Stockfish 19, Sept 2026) it uses one main net (architecture "SFNNv16") with threat and pawn-pair input features. The small/big dual-net scheme (introduced in 16.1) was retired in SF19. Development master has since moved on (SFNNv17–v20: K32H3 king-bucket features, 32 layer stacks). The nets are trained in PyTorch (nnue-pytorch) on more than 100 billion positions scored by Lc0.

### Cited Findings

**Origins and timeline**
- NNUE ("Efficiently Updatable Neural Network") was invented by Yu Nasu for shogi. Motohiro Isozaki integrated it into YaneuraOu in May 2018, and Hisayori Noda (nodchip) ported it to chess/Stockfish in June 2019 — [nnue-pytorch docs/nnue.md](https://github.com/official-stockfish/nnue-pytorch/blob/master/docs/nnue.md)
- NNUE was merged into Stockfish master in August 2020 and was at least 80 Elo stronger than the classical eval on Fishtest. At first it was a "hybrid": NNUE handled balanced material and the classical eval handled the rest, which gave about 10% more speed and about 20 Elo. Stockfish 12 (2 Sept 2020) was the first release with NNUE — [Chessprogramming wiki: Stockfish NNUE](https://www.chessprogramming.org/Stockfish_NNUE)
- Late 2020: Gary Linscott started **nnue-pytorch**, a GPU-based PyTorch trainer. February 2021: a collaboration with the Leela Chess Zero team supplied billions of training positions — [Chessprogramming wiki: Stockfish NNUE](https://www.chessprogramming.org/Stockfish_NNUE)
- **Removal of the hand-crafted eval (HCE):** the official Stockfish 16.1 post (24 Feb 2024) says the release "marks the removal of the traditional handcrafted evaluation and the transition to a fully neural network-based approach" — [Stockfish 16.1 blog](https://stockfishchess.org/blog/2024/stockfish-16-1/). Chessprogramming wiki says "2023: Stockfish 16 removed the hand-crafted evaluation" — [CPW Stockfish NNUE](https://www.chessprogramming.org/Stockfish_NNUE). **Conflict:** the removal most likely landed in the development branch in 2023 and first shipped in a release with 16.1 (Feb 2024). Treat "first release without HCE = 16.1, Feb 2024" as the authoritative statement, since it comes from the official blog.

**Original architecture (SF12, "SFNNv1"): HalfKP 256x2-32-32-1**
- HalfKP inputs: 64 × (64 × 10 + 1) = 41,024 features per perspective (king square × non-king piece × square). Each half has 256 outputs, so 256 × 41,024 = 10,502,144 weights, stored as 16-bit integers. The later layers are 2×256→32, 32→32, 32→1 with clipped ReLU, computed with SIMD (SSE2/AVX2/AVX-512) — [CPW Stockfish NNUE](https://www.chessprogramming.org/Stockfish_NNUE)
- The nnue-pytorch docs call this diagram "HalfKP-40960-256x2-32-32-1" and say "Stockfish slowly transitioned from `256x2->32->32->1` to `1024x2->8->32->1`" — [nnue.md](https://raw.githubusercontent.com/official-stockfish/nnue-pytorch/refs/heads/master/docs/nnue.md)

**HalfKAv2 / HalfKAv2_hm (SF14–SF17 era)**
- HalfKAv2 (Stockfish 14, 2 July 2021): 11×64×64 = 45,056 inputs per side, feeding a 2×520 feature transformer (512 plus 8 PSQT-like outputs that feed the output directly). Eight 512×2→16→32→1 output subnetworks are selected by (piece_count − 1) div 4 — [CPW Stockfish NNUE](https://www.chessprogramming.org/Stockfish_NNUE)
- HalfKAv2_hm: "hm" means horizontally mirrored. The board is mirrored so the own king is always on files e–h, which halves the number of king-square features. HalfKAv2 merges the two kings into one bucket, giving 11 piece buckets instead of 12, and "uses 8% less space" than HalfKA — [nnue.md](https://raw.githubusercontent.com/official-stockfish/nnue-pytorch/refs/heads/master/docs/nnue.md)
- Layer stacks ("multiple subnetworks"): "8 buckets" selected by the integer quotient `(piece_count - 1) / 4`. All stacks are evaluated in one batched layer and the chosen one is gathered — [nnue.md](https://raw.githubusercontent.com/official-stockfish/nnue-pytorch/refs/heads/master/docs/nnue.md)

**Growth of the first layer (L1 = feature-transformer width per perspective). Dates are from the official architecture-history doc** — [nnue_architecture_history.md](https://raw.githubusercontent.com/official-stockfish/nnue-pytorch/refs/heads/master/docs/nnue_architecture_history.md):
- SFNNv5 (2022-05-14 → 2023-05-31): L1 = 1024
- SFNNv6 (2023-05-31): L1 1024 → 1536
- SFNNv7 (2023-07-01): L1 → 2048
- SFNNv8 (2023-09-22 → 2024-04-01): L1 → 2560
- SFNNv9 (2024-04-01 → 2025-11-12): L1 → 3072 (the SF17-era big net)
- **SFNNv10 (2025-11-12 → 2026-02-04): added "FullThreats" input features, L1 reduced to 1024, feature-transformer quantization scale 255.** This is the Stockfish 18 architecture.
- SFNNv11/v12 (Feb 2026): removed piece→king and king→piece threats from FullThreats
- SFNNv13 (2026-02-18): L2 increased to 32
- SFNNv14 (2026-04-02): added opposed-pawn features to FullThreats. v14.1 (2026-05-26) updated the fixed-point quantization.
- SFNNv15 (2026-07-03): no description given
- **SFNNv16 (2026-07-20 → 2026-09-30): added PP_3Wide features.** This is the Stockfish 19 architecture.
- SFNNv17 (2026-09-30): removed the direct PSQT-like connection
- SFNNv18 (2026-10-13): **replaced HalfKAv2_hm with K32Q2** (adds opponent-queen presence to the piece-square features). Layer stacks went from 8 to 32, and K32Q2 weights are quantized to i8.
- SFNNv19 (2026-10-28): replaced K32Q2 with **K32H3**, which adds a third feature block for positions with no rooks or queens
- SFNNv20 (2026-11-09 → open): layer-stack selection now also uses pawn layout and whether either side has at least two non-pawn, non-king pieces
- Note: v17–v20 are development-master architectures after the SF19 release. As of 2026-12-13 I found no release that ships them.

**New feature sets (2025–2026)**
- Full_Threats: models a subset of piece-pair features, "the ones where the first piece attacks the second". Features are mirrored horizontally per perspective, redundant ones are removed, and the weights are quantized to i8 — [nnue.md](https://raw.githubusercontent.com/official-stockfish/nnue-pytorch/refs/heads/master/docs/nnue.md)
- PP_3Wide: "unordered pairs of pawns on the same or adjacent files", stored in i8. Pawn-to-pawn attack features are removed from Full_Threats when PP_3Wide is active — [nnue.md](https://raw.githubusercontent.com/official-stockfish/nnue-pytorch/refs/heads/master/docs/nnue.md)

**Releases**
- **Stockfish 18 (31 Jan 2026):** new SFNNv10 architecture whose input layer adds "Threat Inputs" (which pieces are attacked). Up to +46 Elo vs SF17. "Correction History" in search. New "Shared Memory" support lets multiple processes share net weights. Over 500 million positions/second on the highest-end hardware. Training moved to an automated, reproducible staged framework that "enables training on over 100 billion positions of Lc0 evaluation data" — [Stockfish 18 blog](https://stockfishchess.org/blog/2026/stockfish-18/)
- **Stockfish 19 (5 Sept 2026):** new SFNNv16 architecture. "Removes redundant threat features" (smaller binary) and "adds new pawn-pair features". **"The secondary neural network introduced in Stockfish 16.1 is retired"**, which improves positions where the small net underperformed. Trained with Quantization-Aware Training (QAT) on "hundreds of billions of training positions", all rescored with a strong Leela net. Up to +44 Elo vs SF18. Universal binaries with runtime CPU-feature detection — [Stockfish 19 blog](https://stockfishchess.org/blog/2026/stockfish-19/)

**Dual net ("big/small net") history**
- Stockfish 16.1 (Feb 2024) introduced "Dual NNUE": "a secondary network evaluates positions that are easily decided". The main architecture was at its 8th version — [Stockfish 16.1 blog](https://stockfishchess.org/blog/2024/stockfish-16-1/)
- A user forum post says the choice between nets is made "based on a purely materialistic evaluation" (secondhand, links to `evaluate.cpp`) — [Lichess forum via search](https://lichess.org/@/StockfishNews/blog/stockfish-161-is-here/7I8tz1xD)
- The small net was retired in SF19 (Sept 2026) — [Stockfish 19 blog](https://stockfishchess.org/blog/2026/stockfish-19/)

**Incremental updates (the "UE" in NNUE)**
- Refresh: copy the layer bias, then add the weight column for each active feature. Update: copy the previous accumulator, subtract the columns of removed features, add the columns of added features. With HalfKP, king moves change every feature for that side and force a full refresh. Accumulators are stored on the search stack, not "un-updated" on unmake — [nnue.md](https://raw.githubusercontent.com/official-stockfish/nnue-pytorch/refs/heads/master/docs/nnue.md)
- Design principles: few non-zero inputs ("input sparsity in the order of 0.1%"), inputs that change little between evaluations, and a structure simple enough for low-precision integer inference. The target is "million(s) of evaluations per second per thread", and quantization is called the most important design factor — [nnue.md](https://github.com/official-stockfish/nnue-pytorch/blob/master/docs/nnue.md)

**Quantization (as documented in nnue-pytorch)**
- Feature transformer: int16 accumulators, weights and biases, scaled by 127 so that activations fall in 0..127. int8 would overflow before the clip. SFNNv10 changed the FT quantization scale to 255 ([history](https://raw.githubusercontent.com/official-stockfish/nnue-pytorch/refs/heads/master/docs/nnue_architecture_history.md)).
- Linear layers: int8 weights with scale s_W = 64, so the maximum float weight is 127/64 = 1.984375. int32 accumulation and int32 biases. The output layer maps to an internal range of roughly −10000..10000.
- ClippedReLU converts int32/int16 to int8 clamped to 0..127. Quantmoid4 is a piecewise-quadratic sigmoid approximation using only adds, multiplies and shifts — [nnue.md](https://raw.githubusercontent.com/official-stockfish/nnue-pytorch/refs/heads/master/docs/nnue.md)

**Training**
- nnue-pytorch, trained on GPU. Billions of positions from Lc0 starting Feb 2021. Networks are built by volunteers and tested on Fishtest, and the default net is embedded in the binary — [CPW Stockfish NNUE](https://www.chessprogramming.org/Stockfish_NNUE)
- SF18: >100B positions of Lc0 evaluation data ([SF18 blog](https://stockfishchess.org/blog/2026/stockfish-18/)). SF19: hundreds of billions of positions rescored with a strong Leela net, plus QAT ([SF19 blog](https://stockfishchess.org/blog/2026/stockfish-19/)).

### Inferences
- For a trainer developer: Stockfish's net is a **value-only** network. It has no policy head, and move ordering comes from search heuristics (history tables etc.). Its targets come largely from **Lc0's evaluations** (distillation from a large GPU net into a tiny CPU net), blended with game results. So in data terms, the strongest CPU engine is partly downstream of Lc0.
- Since about 2025 the trend has reversed from "make L1 wider" (up to 3072) toward **richer sparse input features** (threats, pawn pairs, queen presence, king buckets) with a *narrower* L1 (1024) and more output buckets (8 → 32 layer stacks in master). Feature engineering of the sparse input layer is now where most of the gains come from.
- Retiring the small net in SF19 suggests the main net became cheap enough (L1 = 1024 vs 3072) that a separate fast net no longer pays off. This is an inference; the blog only states the strength rationale.

### Gaps
- No primary source found giving exact SF19 (SFNNv16) sizes beyond L1 = 1024 (from v10) and L2 = 32 (from v13), such as the L3 size, number of layer stacks, threat-feature count, or PP_3Wide count. The history doc refers to per-version SVG diagrams that could not be read as text.
- Small-net dimensions (SF16.1–SF18) and the exact material threshold for using it were not found in a primary source.
- I did not find the exact commit date for HCE removal in master, so the conflict between "2023 / SF16" and "Feb 2024 / SF16.1" is resolved only by preferring the official blog.

---

## 2. How does Stockfish's search work, and how fast is it?

### Takeaway
Stockfish uses iterative deepening with aspiration windows around a Principal Variation Search (a negamax alpha-beta variant), with quiescence search at the leaves and a shared transposition table. It relies heavily on pruning (null-move, futility/reverse futility, move-count pruning, SEE pruning, ProbCut, razoring) and on reductions/extensions (late-move reductions, singular extensions). Move ordering is driven by history tables, and recent versions add "correction history". Multi-threading uses Lazy SMP (since SF7, 2016). None of this is neural. Speed: the official SF18 post cites over 500M nodes/s on the highest-end hardware. Typical desktop figures (tens of millions of nodes/s) come only from secondary sources.

### Cited Findings
- Search features: iterative deepening, aspiration windows, "improving" heuristic, Principal Variation Search, transposition table (shared, 10 bytes/entry, 3 entries per cluster, depth-preferred replacement, prefetch), move ordering (MVV/LVA, SEE, capture history, history heuristic, continuation history, counter-move history since SF7), restricted singular extensions, futility pruning, move-count-based pruning, null-move pruning (dynamic reduction, verification at high depth), static null-move pruning (reverse futility), ProbCut, SEE pruning, late-move reductions, internal iterative reductions, razoring, quiescence search, Syzygy tablebases — [CPW: Stockfish](https://www.chessprogramming.org/Stockfish)
- Parallelism: Young Brothers Wait Concept before Stockfish 7, **Lazy SMP since Stockfish 7 (Jan 2016)** — [CPW: Stockfish](https://www.chessprogramming.org/Stockfish)
- Fishtest (written by Gary Linscott, started 2013) is a distributed volunteer testing framework. It had 2,226 testers and 363 developers as of July 2024 — [CPW: Stockfish](https://www.chessprogramming.org/Stockfish)
- SF18 introduced search "Correction History", which adjusts static evaluations based on patterns found during search. It also improved stalemate and fortress handling and refined thread interaction — [Stockfish 18 blog](https://stockfishchess.org/blog/2026/stockfish-18/)
- Speed: "searches over 500 million positions per second on the highest-end hardware" — [Stockfish 18 blog](https://stockfishchess.org/blog/2026/stockfish-18/)
- Typical speed (secondary, unverified): Stockfish at roughly 20–60 million nps on CPU — [chessmovefinder.com (secondary)](https://chessmovefinder.com/learn/engines/stockfish-vs-leela)

### Inferences
- The 500M nps figure is for many-core server hardware. On a typical 8–16-core desktop, the secondary estimate of tens of millions of nps is plausible, but it is not confirmed by a primary benchmark.
- Because each NNUE evaluation must cost on the order of a microsecond or less to sustain these node rates, the net has to be tiny and incremental. This is the fundamental design constraint that separates NNUE from Lc0-style nets.

### Gaps
- No primary-source nps figure for a "typical" consumer CPU (Stockfish's `bench` gives per-machine numbers, but no published official table was found).
- No primary-source description of the 2025–2026 search changes beyond correction history (SF19 blog doesn't discuss search).

---

## 3. How does Leela Chess Zero work, and why does it need a GPU?

### Takeaway
Lc0 is an open-source AlphaZero-style engine. A single large network outputs a **policy** (prior over moves), a **value** (win/draw/loss), and a moves-left estimate. These guide a Monte-Carlo tree search with PUCT selection, so no alpha-beta is used. Since 2022 the networks are encoder-only transformers with 64 square tokens. The flagship BT4 (Feb 2024) has 15 layers, 1024-dim embeddings and 32 heads, about 191M parameters and about 7.6 GFLOPs per position. That is billions of FLOPs per evaluation versus NNUE's tiny incremental update, so Lc0 needs GPU batching and searches only about 10⁴ nodes/s instead of 10⁷–10⁸.

### Cited Findings
- History: started by Gary Linscott (a Stockfish co-author) as an adaptation of Gian-Carlo Pascutto's Leela Zero (Go). It was rewritten as "Lc0" by a team around Alexander Lyashuk. GPL v3, UCI — [CPW: Leela Chess Zero](https://www.chessprogramming.org/Leela_Chess_Zero)
- Search: AlphaZero-style MCTS. The policy narrows search to likely moves, and selection uses PUCT (a UCT variant) — [CPW: Leela Chess Zero](https://www.chessprogramming.org/Leela_Chess_Zero). (Note: the CPW page also mentions "a fast rollout policy", which describes the original AlphaGo. AlphaZero/Lc0 replace rollouts with the value head; treat that CPW wording with caution.)
- Backends: CPU (BLAS, DNNL) and GPU (CUDA, cuDNN, OpenCL, DX12, Metal, ONNX, oneDNN). Not every architecture is supported on every backend — [CPW: Leela Chess Zero](https://www.chessprogramming.org/Leela_Chess_Zero)
- Training: distributed self-play. Volunteers' clients play games and upload them, and a server trains new nets (Python/TensorFlow) and distributes the weights — [CPW: Leela Chess Zero](https://www.chessprogramming.org/Leela_Chess_Zero)
- Older CNN architecture: 112 input planes of 8×8. Residual blocks with two 3×3 convs plus Squeeze-and-Excitation, typical sizes 10×128, 20×256, 24×320. The policy head is convolutional, giving an 1858-length move vector. The value head is WDL softmax (3 outputs). There is also a moves-left head — [lczero.org: Network topology](https://lczero.org/dev/backend/nn/)
- Since 2022 the architecture has been transformer-based — [CPW: Leela Chess Zero](https://www.chessprogramming.org/Leela_Chess_Zero)
- Transformer details (Lc0 blog, Feb 2024): encoder-only, Post-LayerNorm, DeepNet init, **64 tokens (one per square)** with token order flipped by side to move, mish FFN activations. Inputs are one-hot pieces for the current and last 7 plies plus castling/en passant/rule-50/repetition and a learned positional embedding. **Smolgen** generates dynamic per-head attention biases and is estimated to give the strength of a model about 50% larger for about 10% throughput cost. A new embedding adds about 15% effective size for 5% latency. MoE, GLU and larger FFN ratios did not help — [Lc0 blog: Transformer Progress](https://lczero.org/blog/2024/02/transformer-progress/)
- Model table from the same post:

  | Model | Params | GFLOPs/pos | Policy Elo vs T78 | Date | Layers | Emb | FFN | Heads |
  |---|---|---|---|---|---|---|---|---|
  | T78 (CNN) | 194.5M | 12.45 | – | 12/2021 | – | – | – | – |
  | BT1 | 92M | 5.637 | +13 | 8/2022 | 12 | 1024 | 1536 | 8 |
  | BT2 | 82M | 3.964 | +123 | 3/2023 | 15 | 768 | 1024 | 12 |
  | BT3 | 105.5M | 4.158 | +179 | 10/2023 | 15 | 768 | 1024 | 24 |
  | BT4 | 191.3M | 7.613 | +270 | 2/2024 | 15 | 1024 | 1536 | 32 |

  — [Lc0 blog: Transformer Progress](https://lczero.org/blog/2024/02/transformer-progress/). A 2026 note on that page says it is superseded by the **ICLR 2026 "Chessformer" paper**, in which BT4 is called "Leela-CF".
- Related paper: Monroe & Chalmers, "Mastering Chess with a Transformer Model" (arXiv 2409.12272). CF-240M has 15 layers, emb 1024, 32 heads, FFN 4096, 243M params, trained on 8×A100 for 3.7M steps at batch 4096 on about 500M Lc0 self-play games (mid-2023 to mid-2024). It uses Shaw-style relative position encodings and a 64×64 start/destination policy logit matrix with promotion biases and illegal-move masking. The value heads are WDL plus short-term/q heads. CF-6M-policy beats the AlphaZero policy at 8× fewer FLOPs, and CF-240M-policy matches DeepMind/Ruoss et al.'s 270M searchless model on puzzles at 30× fewer FLOPs — [arXiv 2409.12272v2](https://arxiv.org/html/2409.12272v2)
- Official recommended nets (page last updated 2024-08-17): **BT4-1024x15x32h-swa-6147500** (very large, about 4 GB GPU memory, 330 MB file), BT3-768x15x24h (2.6 GB), T82-768x15x24h (2.4 GB), T1-512x15x8h-distilled (GPU/CPU), T1-256x10-distilled (GPU/CPU). Only the medium/small nets are listed as usable on CPU. Advice: "use the largest network your hardware supports" — [lczero.org: Best Nets](https://lczero.org/dev/wiki/best-nets-for-lc0/)
- Lc0 nps (secondary, unverified): about 20,000–80,000 nps on GPU ([chessmovefinder.com](https://chessmovefinder.com/learn/engines/stockfish-vs-leela)). "Leela on a GPU at 30,000 nodes per second is a different engine from Leela on a laptop CPU at 300" ([aichess.co.uk](https://aichess.co.uk/engines-compared/)).
- Competitive results: Lc0 won the TCEC Superfinal in Season 15 (53½–46½) and Season 17 (52½–47½) and lost Season 14 by 50½–49½ — [CPW: Leela Chess Zero](https://www.chessprogramming.org/Leela_Chess_Zero). At TCEC S23 Superfinal Leela lost 19 game pairs and won 2. Across S24+S25 it lost 9 and won 5 — [Lc0 blog](https://lczero.org/blog/2024/02/transformer-progress/). A secondary site claims SF beat Leela 57.5–42.5 in the TCEC S28 Superfinal (Oct 2026) — [chessmovefinder.com (secondary, unverified)](https://chessmovefinder.com/learn/engines/stockfish-vs-leela)

### Inferences
- **Why a GPU:** BT4 costs about 7.6 GFLOPs per position ([Lc0 blog](https://lczero.org/blog/2024/02/transformer-progress/)), while NNUE targets "millions of evaluations per second per thread" ([nnue.md](https://github.com/official-stockfish/nnue-pytorch/blob/master/docs/nnue.md)). A dense 191M-param transformer cannot be updated incrementally, so every node is a full forward pass. GPUs make this tractable by batching hundreds of positions per forward pass. That is why the out-of-memory advice talks about `max_batch` and `minibatch-size`.
- For a trainer developer, Lc0's net is the closest analogue to a "neural chess player": it has both a policy and a value head and is strong even with no search. BT4's raw policy is about 270 Elo above T78 ([Lc0 blog](https://lczero.org/blog/2024/02/transformer-progress/)). Stockfish's NNUE is useless without search.
- Lc0 and Stockfish are symbiotic: Lc0 self-play and evaluations are the main training-data source for Stockfish's nets (see §1).

### Gaps
- I found no primary source for the current (late-2026) best Lc0 net. A BT5 was "planned" in the Feb 2024 blog, but I found no release notes, parameter counts or benchmarks for BT5 or later nets. The official best-nets page is dated 2024-08-17.
- I did not read the ICLR 2026 Chessformer paper itself.
- No primary-source Lc0 nps benchmarks per GPU.

---

## 4. Strength scaling: CPU vs GPU, fast vs slow time controls

### Takeaway
The sources agree that Stockfish (CPU, alpha-beta + NNUE) is the strongest engine overall in 2025–2026, and that Lc0's strength depends heavily on GPU hardware and net size. Sourced quantitative evidence on time-control scaling was thin in this session.

### Cited Findings
- Lc0 says there is no single best net. The right one "depends mostly on the right size for your hardware and time controls", and you should use the largest net your hardware supports — [lczero.org: Selecting Network / Best Nets](https://lczero.org/dev/wiki/best-nets-for-lc0/)
- "Smaller models are faster to calculate than larger models", and larger models can reach greater strength — [CPW: Leela Chess Zero](https://www.chessprogramming.org/Leela_Chess_Zero)
- Leela on a GPU at about 30k nps vs a laptop CPU at about 300 nps "is a different engine" — [aichess.co.uk (secondary)](https://aichess.co.uk/engines-compared/)
- Secondary claim: the best Lc0 on CCRL Blitz (3696) is below single-CPU Stockfish 17.1 (3771) — [chessmovefinder.com (secondary)](https://chessmovefinder.com/learn/engines/stockfish-vs-leela)
- Dragon's MCTS mode is believed by its developers to benefit from as many as 64 threads, and its MCTS moves are described as "more human-like and more tricky for humans" — [Komodo/Dragon via search; developer claims](https://www.chessprogramming.org/Dragon_by_Komodo_Chess)

### Inferences
- Since Lc0's per-node cost is about 10³–10⁴× higher than Stockfish's, Lc0 relies on a much stronger per-node judgment (policy and value) and should suffer more at very short time controls or on weak hardware. This is consistent with the "300 nps on a laptop" remark, but I found no controlled primary study.
- On CPU-only rating lists such as CCRL, Lc0 is structurally handicapped, so comparisons across lists depend heavily on hardware parity rules.

### Gaps
- No primary or controlled source for Elo-vs-time-control curves (bullet vs classical) for Stockfish vs Lc0, or for Lazy SMP thread-scaling numbers.
- The TCEC S28 result and the CCRL figures above come only from secondary sites and should be verified on tcec-chess.com or computerchess.org.uk/ccrl before being cited as fact.

---

## 5. The other top engines (brief)

### Takeaway
Every other top CPU engine copies Stockfish's template: hand-written alpha-beta/PVS search with Lazy SMP plus a quantized NNUE eval. They differ in input features (king buckets, threat inputs), trainers (often the open-source **bullet** trainer or custom CUDA trainers), and data (own self-play vs Lc0 data). Dragon is the exception, with an optional MCTS mode on top of NNUE.

### Cited Findings
- **Torch (Chess.com):** added to Chess.com analysis on 18 Oct 2023. Described as a lightweight net built on PyTorch-NNUE. No architecture details were found — [search result citing Chess.com help](https://support.chess.com/en/articles/9462780). As of 18 July 2024, Obsidian's README ranked Torch second only to Stockfish at 10+1s — [Obsidian GitHub](https://github.com/gab8192/Obsidian)
- **Berserk** (Jay Honnold, C, GPL-3, first release Feb 2021): "Version 5 marked the end of Hand Crafted Evaluation". Berserk 6+ uses NNUE with "an own network architecture". Search uses negamax/PVS, Lazy SMP, iterative deepening, aspiration windows and a TT — [CPW: Berserk](https://www.chessprogramming.org/Berserk)
- **Obsidian** (Gabriele Lombardo, started April 2023): its net is "trained on Lc0 data" with the **bullet** trainer. It claimed 3rd strongest at 10+1s (18 July 2024) and 3rd in SPCC (Jan 2025) — [Obsidian GitHub](https://github.com/gab8192/Obsidian)
- **Caissa** (Witek902): NNUE `(32×768 + 60144 threats → 768) × 2 → 16 → 32 → 1`. Piece features are 768 per perspective with horizontal symmetry and 32 king buckets. There are 60,144 threat features in a separate i8 accumulator. Pairwise activation gives 384 values per perspective, and 16 output-net variants are selected by piece count and queen presence. QAT, sparse first-layer inference. Trained on 20.5B+ self-play positions with a custom CUDA trainer (AdamW, cosine LR). Search: PVS, LMR, NMP, ProbCut, razoring, futility, singular extensions, correction history. CCRL as of Sept 2026: Blitz 3745 (#13, v1.22), 40/15 3628 (#15, v1.26) — [Caissa GitHub](https://github.com/Witek902/Caissa)
- **PlentyChess** (Yoshie2000): "threat-input network", trained with **bullet** on 15B+ self-generated positions (standard + FRC) with partial self-distillation. Fathom tablebase probing. As of 4 Nov 2025: CCRL #2 (3642), SPCC #3 (3789), CEGT #3 (3603) — [PlentyChess GitHub](https://github.com/Yoshie2000/PlentyChess)
- **Dragon by Komodo:** combines NNUE eval with Komodo's search, either classical alpha-beta or MCTS. The net was trained with supervision from GM Larry Kaufman and reinforcement learning on billions of Komodo positions. Dragon 3 (26 Apr 2022) was about 132 Elo stronger than Dragon 2 in MCTS mode (developer estimate). Final version Dragon 3.3 was released 4 Oct 2023 — [CPW: Dragon by Komodo Chess](https://www.chessprogramming.org/Dragon_by_Komodo_Chess); [komodochess.com Dragon 3](https://komodochess.com/dragon-3.htm)

### Inferences
- Threat inputs (Caissa, PlentyChess, Stockfish 18+) are the 2025–2026 consensus innovation for NNUE input layers.
- The **bullet** trainer (github.com/jw1912/bullet) is the de facto open trainer outside Stockfish's nnue-pytorch. A developer building an NNUE trainer should study both.

### Gaps
- No architecture details found for Torch, Obsidian (beyond the trainer and data source), Berserk (beyond "own architecture") or PlentyChess layer sizes.
- No 2026 primary data on Torch's current strength or development status, and none on Dragon after 3.3.

---

## 6. Maia and Maia-2 (human-like engines)

### Takeaway
Maia (KDD 2020) is an AlphaZero/Lc0-style network trained on human online games to **predict the move a human of a given rating would play**, not the best move. Maia-2 (NeurIPS 2024) replaces the per-rating-band models with one unified, skill-conditioned residual network and is "the most accurate human move predictor by far". For a neural chess trainer, Maia/Maia-2 are the reference baselines for human-move prediction, which is a policy-only objective distinct from Stockfish/Lc0's objective of playing the best move.

### Cited Findings
- Maia: "Aligning Superhuman AI with Human Behavior: Chess as a Model System" by McIlroy-Young, Sen, Kleinberg and Anderson (arXiv June 2020, KDD 2020). It is a customized AlphaZero-style engine trained on human games that predicts human moves more accurately than existing engines and can be tuned to a specific skill level. The paper also includes a network predicting whether a player will blunder on the next move — [arXiv 2006.01855](https://arxiv.org/abs/2006.01855)
- Maia-2: "A Unified Model for Human-AI Alignment in Chess" by Tang, Jiao, McIlroy-Young, Kleinberg, Sen and Anderson (NeurIPS 2024). The original Maia used separate models per skill level, which gave incoherent predictions across levels. Maia-2 is one residual-network model with a skill-aware attention module (channel-wise patching) that fuses player strength with the position encoding. It beats original Maia by almost 2 percentage points in move-prediction accuracy and is more coherent across skill levels. Linear probes show skill-dependent concepts such as board evaluation. Code is at github.com/CSSLab/maia2 — [NeurIPS 2024 / arXiv 2409.20553](https://arxiv.org/abs/2409.20553v1)
- Follow-up work exists. For example, "UniMaia: Steering Chess Policies with Language for Human-like Play" (arXiv 2605.27767, 2026) appeared in search results but was not read — [arXiv 2605.27767](https://arxiv.org/pdf/2605.27767)

### Inferences
- Maia sits in the same family as Lc0 (policy network over moves, residual CNN), but it is trained by supervised learning on human games instead of self-play RL, and its target is human choice rather than optimal play. A developer's trainer could reuse Lc0/Maia-style input encodings and policy heads and condition on rating as Maia-2 does.

### Gaps
- Not verified in this session: Maia-1 network size (blocks/filters), exact rating bands, the accuracy numbers (about 50% top-1 is commonly cited but was not confirmed here), the Lichess dataset size, and whether Maia uses search at inference (commonly used at 1 node, but not confirmed here). The full Maia/Maia-2 papers should be consulted for these.
