# Benchmarks

## Inference

<!-- inference:start -->
Measured 2026-12-12 23:01:59 on `Windows-10-10.0.26300-SP0`, 12 logical CPUs, torch 2.14.0+cpu (4 intra-op threads = the serving default `min(4, cpus/2)`, override `CHESS_ML_TORCH_THREADS`). Model `human-transformer-v1` (transformer, 648,191 params). System CPU load from other processes at start: 100% (numbers on a shared/loaded machine are pessimistic). Raw JSON: `artifacts/benchmarks/inference_20261212-230459.json` (regenerate with `chess-ml benchmark`).

**Forward pass (pre-encoded tensors), p50:**

| backend | batch | ms / batch (p50) | ms (p95) | positions/s |
|---|---:|---:|---:|---:|
| cpu_fp32 | 1 | 95.001 | 175.588 | 10.5 |
| cpu_fp32 | 16 | 162.486 | 334.633 | 98.5 |
| cpu_fp32 | 64 | 295.822 | 417.108 | 216.3 |
| cpu_fp32 | 256 | 559.521 | 625.514 | 457.5 |
| cpu_int8 | 1 | 83.821 | 111.038 | 11.9 |
| cpu_int8 | 16 | 134.226 | 308.121 | 119.2 |
| cpu_int8 | 64 | 283.705 | 433.97 | 225.6 |
| cpu_int8 | 256 | 564.3 | 701.317 | 453.7 |

* Board+context encoding: **527.5 µs/position** (python-chess; runs in the caller threads).
* Dynamic INT8 (`quantize_dynamic` on `nn.Linear`): top-1 agreement with fp32 0.982; helps: **no** -> `quantize_cpu_inference` stays off (default). The conv policy/value heads and attention matmuls are not quantised by dynamic quantisation, so the Linear-only gain is small for this net.
* Memory (RSS): 218.4 MB before the model, 226.0 MB after loading, 290.1 MB with the serving engine.
* Engine `evaluate` batch 1: cold 77.891 ms, cached 0.3457 ms (**225.3x** from the position cache); batch 64 end-to-end 277.56 ms (230.6 positions/s incl. encoding).

**Micro-batcher under concurrent single-position clients** (window 2.0 ms, max batch 64):

| clients | batched pos/s | mean batch | p50 ms | p95 ms | direct (no batcher) pos/s | direct p50 ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 12.6 | 1.0 | 88.58 | 122.13 | 13.7 | 66.79 |
| 4 | 36.0 | 2.68 | 100.78 | 234.82 | 8.3 | 470.87 |
| 16 | 44.3 | 8.5 | 347.19 | 563.85 | 11.4 | 1309.28 |

**Intra-op thread sweep (fp32 forward, p50):**

| threads | batch 1 ms | batch 64 ms | batch 64 pos/s |
|---:|---:|---:|---:|
| 1 | 13.39 | 209.358 | 305.7 |
| 2 | 13.781 | 310.321 | 206.2 |
| 4 | 44.44 | 116.259 | 550.5 |
| 12 | 78.808 | 301.39 | 212.3 |

**SelectMove latency by tier** (engine in-process, distinct positions, cold cache):

| tier | simulations | p50 ms | p95 ms |
|---|---:|---:|---:|
| beginner | 0 | 91.1 | 161.2 |
| casual | 0 | 82.3 | 127.9 |
| intermediate | 16 | 799.2 | 1143.2 |
| advanced | 32 | 793.0 | 1039.1 |
| expert | 64 | 1011.5 | 1810.1 |
| master | 128 | 1370.5 | 1673.0 |

Notes: SelectMove here uses explicit seeds, so it always runs the full simulation budget. Unseeded requests (`seed = 0`, the normal live-game case) also get a latency guard (`MoveSelector.search_budget_ms`, 1.5 s): the simulation count is capped (floor 16) from a running ms-per-simulation estimate, so an overloaded host plays shallower search rather than missing the move-latency target. With one client the batcher adds no window (it only waits when more than one caller is in flight); with concurrent clients it merges their forward passes, which is where the throughput gain over a lock-serialised engine comes from. Small-batch latency is very sensitive to oversubscribed cores, which is why serving pins a few intra-op threads.
<!-- inference:end -->

## Track A

<!-- track-a:start -->
Track A = supervised imitation of CC0 Lichess games (`chess-ml ingest` -> `chess-ml train-human`).

**Data (`data/processed/v2`, built by `chess_ml.data.pgn_pipeline` from all 12,000 games of `data/raw/lichess_cc0_human_sample.pgn`, position sample rate 0.5):** 241,499 train / 41,743 val / 51,257 test positions, player-disjoint and game-disjoint. Players of the original `data/processed` split were pinned to their old split (`split_overrides`, recovered by matching encoded positions: 1449/291/304 players vs. 1451/289/304 in the old manifest), so **neither v0 nor v1 has trained on any test player** and both test sets below are clean for both models.

**Run `human-transformer-v1`:** compact transformer (648,191 params), initialised from `human-transformer-v0`, 1 epoch over the v2 train split, AdamW (lr 4e-4, wd 0.01, betas 0.9/0.98) with 40-step warm-up + cosine to 0.1x, batch 512, label smoothing 0.05, loss weights policy 1 / value 0.5 / Elo 0.2 / style 0.05 / time 0.1, dropout disabled (CPU: attention-dropout RNG was ~1/3 of step time), 6 threads on a 12-thread CPU that was shared with an unrelated 8-core job (~130-185 positions/s). Wall time 30.4 min; the 30-min budget stopped it at step 450/471 (LR already at its floor). Early stopping monitored legal-masked val NLL (2.414 -> 2.373 -> 2.349 at steps 150/300/450).

**Held-out TEST, v2 split (51,257 positions):**

| metric | v0 (`human-transformer-v0`) | v1 (`human-transformer-v1`) |
|---|---:|---:|
| Top-1 (raw 4672-way argmax) | 0.2838 | 0.3229 |
| Top-1 (legal-masked) | 0.2948 | 0.3316 |
| Top-3 (legal-masked) | 0.5231 | 0.5694 |
| Top-5 (legal-masked) | 0.6394 | 0.6860 |
| Policy NLL (raw) | 2.7586 | 2.5297 |
| Policy NLL (legal-masked) | 2.6462 | 2.3488 |
| WDL accuracy | 0.5632 | 0.6188 |
| Value CE | 1.2153 | 0.7885 |
| Elo MAE (Elo) | 100.2557 | 44.3548 |
| Decision-time MAE (s) | 3.0967 | 2.7689 |

**Original `data/processed/test.npz` (11,693 positions, `chess-ml evaluate ... --data-dir data/processed`):** v0 top-1 0.2815 / masked 0.2946 / masked NLL 2.664; v1 top-1 **0.3069** / masked **0.3165** / masked NLL **2.406**.

**Per skill bucket (test v2, legal-masked top-1; bucket = mover's rating):**

| bucket | positions | v0 | v1 | v1 with Elo features fixed at 1500 |
|---|---:|---:|---:|---:|
| beginner | 40 | 0.2250 | 0.2750 | 0.2000 |
| casual | 7445 | 0.2829 | 0.3260 | 0.3202 |
| intermediate | 11549 | 0.2979 | 0.3398 | 0.3387 |
| advanced | 11117 | 0.2990 | 0.3358 | 0.3347 |
| expert | 10863 | 0.2982 | 0.3298 | 0.3249 |
| master | 10243 | 0.2919 | 0.3238 | 0.3203 |

Skill-conditioning ablation (same positions, Elo features replaced by 1500): masked top-1 0.3316 -> 0.3284, masked NLL 2.3488 -> 2.3626. The network uses its skill input, but the measurable gain on move prediction is small (~0.3 pp); the bucket with the largest gain is the one furthest from 1500 (beginner, only 40 positions, so noisy). Elo is partly inferable from the position itself.

**Opening behaviour (start position, prior at Elo 800 / 1500 / 2200):** v0 1.e4 0.032 / 0.025 / 0.021 and 1.Nf3 0.47 / 0.50 / 0.51 (an artefact of its earlier RL tuning); v1 1.e4 0.61 / 0.58 / 0.42, 1.d4 0.19 / 0.24 / 0.33, 1.Nf3 0.04 / 0.05 / 0.09 (the data: 1.e4 55%, 1.d4 24%, 1.Nf3 5%, with stronger players choosing d4/Nf3/c4 more often).

**Personalities (learned conditioning only, 70 human positions, raw prior at 1500):** mean pairwise JS divergence v0 0.0071 / v1 0.0019 (max pair v1 0.0040). For scale, moving the v1 Elo conditioning by +100 gives 0.00008 and by +400 0.00094. Expected forcing-move rate (captures + checks) under v1 ranges from 0.254 (defensive_positional) to 0.268 (tactical_specialist). v1 re-learned the style embeddings against the new behavioural labels (see `STYLE_RULE` in `pgn_pipeline.py`) and its personalities are weaker than v0's, but they point the right way. Per-player style labels explain only a little of move choice once position and rating are known.

v1 was registered with `make_default=if_better` (test top-1 >= v0's on both the raw and masked metric).

### v2: 34x more human games

**Data (`data/processed/v3`):** the 12,000-game CC0 sample plus 400,000 games streamed from the Lichess open database, November 2026 (CC0; `scripts/fetch_lichess.py` keeps only rated games with clocks and base + 40 x increment >= 180 s, so no bullet). Of the 412,000 parsed games, 406,901 were accepted (5,098 were shorter than 10 plies). That gives 1,228,729 train / 174,886 val / 195,519 test positions. The split is by player: train, val and test have 0 players in common and 0 games in common. The 8,187 players from the earlier splits keep their old split (`v2_split_overrides.json`), so the new test set still has no player that v0 or v1 trained on. Ingestion took 27.6 min.

**Run `human-transformer-v2`:** v1's settings, initialised from v1. 2 epochs (4,798 steps of 512), 10 threads, ~520 positions/s on an otherwise idle CPU. Wall time 78.5 min.

**Held-out TEST, v3 split (195,519 positions, 20,315 test players):**

| metric | v1 | **v2** |
|---|---:|---:|
| Top-1 (raw) | 0.3233 | **0.3800** |
| Top-1 (legal-masked) | 0.3320 | **0.3855** |
| Top-3 (legal-masked) | 0.5719 | **0.6384** |
| Top-5 (legal-masked) | 0.6851 | **0.7497** |
| Policy NLL (legal-masked) | 2.3471 | **2.0885** |
| WDL accuracy | 0.5796 | **0.6068** |
| Value CE | 0.8361 | **0.7877** |

| bucket (mover's rating) | positions | v1 masked top-1 | v2 masked top-1 |
|---|---:|---:|---:|
| beginner | 2,950 | 0.3258 | 0.3641 |
| casual | 27,908 | 0.3319 | 0.3797 |
| intermediate | 60,802 | 0.3377 | 0.3926 |
| advanced | 74,528 | 0.3312 | 0.3866 |
| expert | 19,596 | 0.3341 | 0.3845 |
| master | 9,735 | 0.3009 | 0.3573 |

Each bucket gains 3.8 to 5.6 points. With the Elo features fixed at 1500, masked top-1 falls only from 0.3855 to 0.3843 overall, but the beginner bucket gains from it (0.3641 to 0.3722), so skill conditioning is still weak. The style and Elo auxiliary heads score near-perfectly (style accuracy 0.9999, Elo MAE 14) only because the target personality and Elo are also network inputs. Those two numbers say nothing about prediction quality.

**Playing strength (raw policy, no search):** v2 vs v1 over 200 colour-balanced games: +132 =16 −52, score 0.700 [0.633, 0.759], about +150 Elo. On the fixed benchmark pool over 160 games, v2 scored 0.706 [0.652, 0.761] and v1 0.553 [0.502, 0.604]. Against Stockfish skill 0: v2 0.300, v1 0.175. Against greedy-material: v2 0.988, v1 0.863.

v2 met `make_default=if_better` against v1 and is now the default model. It also seeded the search self-play evolution run (see `EVOLUTION.md`).
<!-- track-a:end -->

## Evolution

<!-- evolution:start -->
All numbers come from runs on the shared 12-logical-CPU Windows development machine (torch 2.14 CPU). Other workloads held it at about **100% CPU** throughout (an unrelated training job, the Track A agent and the test suite), so absolute throughput is pessimistic. See [EVOLUTION.md](EVOLUTION.md) for the algorithm.

### Encoder speed-up (self-play hot path)

`core/board_encoding.py` was rewritten with bitboard arithmetic:
- bit-sliced attacker counting: a ripple-carry adder over whole bitboards, with pawn attacks as two shifted masks;
- one `numpy.unpackbits` per call;
- a halfmove-bounded repetition pre-filter.

Check counts for the context vector come from precomputed "check squares" plus discovered-check lines instead of push/pop.

Outputs are **bit-identical** to the original implementation. `tests/core/test_board_encoding_equivalence.py` compares a frozen copy of the original on 3500+ random-game positions plus special FENs (castling, en passant, promotions, mate, stalemate, repetition), for planes, context vectors and move counts.

Same process, same 3000 positions, best of 5, measured while the machine was saturated:

| | before (µs/position) | after (µs/position) | speed-up |
|---|---:|---:|---:|
| `encode_board`, one board per call | 888 | 145 | 6.1× |
| `encode_boards`, batch of 64 (the path self-play uses) | 888 | 55 | **16.2×** |
| context vector (`build_context_from_board` + `encode_context_vector`) | 870 | 328 (184 when the legal moves are passed in) | 2.7× (4.7×) |
| python-chess legal-move generation, for reference | 159 | — | — |

On a less loaded moment, single-board encoding measured 190 → 24 µs (8×). Single-call numpy overhead dominates after the rewrite, so the batch API is what the game loop uses. `NeuralAgent` also caches the conditioning-only half of the context vector and reuses the legal-move list it already generated.

### Real run: `evo-cpu-demo`

```
python -m chess_ml.evolution.run --run-id evo-cpu-demo --population 6 --generations 6 --patience 10 \
  --selfplay-games-per-member 24 --tournament-games 90 --benchmark-games 48 --gating-games 40 \
  --max-plies 200 --elite-count 2 --seed 2026 --workers 4 --opt-max-train-steps 12 \
  --opt-human-eval-positions 1000 --opt-puzzle-limit 200 --opt-acpl-moves 24
python -m chess_ml.evolution.report ../artifacts/runs/evo-cpu-demo --rebenchmark-games 160 --workers 4
```

**Setup**

- Seed: `human-transformer-v1`, the registry default at start (0.65 M params).
- Fixed pool: random, greedy-material, frozen seed, and Stockfish 19 at Skill Level 0 limited to 2000 nodes.
- Every network game is played at Elo-1900 conditioning with evaluation temperature 0.2.
- Fitness uses the default weights, with Stockfish ACPL and blunder metrics on.
- 4 single-threaded worker processes.

**Volume and speed**

- 6 generations, **3,060 games**, 367,099 plies, 24 networks created.
- **25.9 min wall** time, which is **~7,100 games/hour including training**.
- Game play averaged **172 positions/s per worker process** (1.43 games/s per process). That is 300,557 network-move positions, 2,139 process-seconds of game play spread over 4 workers.

Mean wall time per generation by phase:

| self-play + training (4–6 members in parallel) | tournament | benchmark | metrics | gating | selection |
|---:|---:|---:|---:|---:|---:|
| 156 s | 24 s | 45 s | 13 s | 10 s | <1 s |

Inside the first column, the per-member work (summed across workers) was 68 s of self-play and 330 s of gradient steps.

| gen | best member | best member's benchmark [95% CI] | best Elo (seed = 1500) [95% CI] | mean benchmark | mean val top-1 | mean similarity to seed | gating (score vs champion, Wilson LB) |
|---|---|---|---|---|---|---|---|
| seed | — | 0.417 [0.30, 0.54] | 1500 (anchor) | — | 0.329 | 1 | — |
| 0 | g000-m00 | 0.521 [0.39, 0.65] | 1524 [1422, 1625] | 0.477 | 0.315 | 0.975 | kept (0.50, LB 0.35) |
| 1 | g001-m00 | 0.479 [0.35, 0.61] | 1503 [1401, 1604] | 0.469 | 0.316 | 0.972 | kept (0.50, LB 0.35) |
| 2 | g002-m00 | 0.500 [0.37, 0.63] | 1491 [1389, 1593] | 0.455 | 0.314 | 0.974 | kept (0.50, LB 0.35) |
| 3 | g003-m00 | 0.500 [0.37, 0.63] | 1527 [1425, 1629] | 0.465 | 0.316 | 0.975 | kept (0.46, LB 0.32) |
| 4 | g004-m04 | 0.510 [0.38, 0.64] | 1498 [1395, 1601] | 0.477 | 0.317 | 0.972 | kept (0.54, LB 0.39) |
| 5 | g005-m01 | 0.521 [0.39, 0.65] | 1526 [1423, 1628] | 0.450 | 0.315 | 0.973 | kept (0.42, LB 0.29) |

The champion stayed the seed through all 6 generations. No challenger passed gating; the best head-to-head result was 0.54 over 40 games with a Wilson lower bound of 0.39.

**Held-out comparison: seed vs the best final member** (`g005-m01`)

Its lineage is `human-transformer-v1 → g000-m00 → g001-m00 → g002-m03 → g003-m01 → g004-m01 → g005-m01`. It took two gradient steps (gen 0 and gen 2) and survived as an elite since gen 3.

| | seed | best final member |
|---|---:|---:|
| Re-benchmark, 160 games on a fresh fixed opening suite | 0.438 [0.369, 0.506] | 0.484 [0.416, 0.553] |
| vs random | 0.68 | 0.68 |
| vs greedy-material | 0.54 | 0.65 |
| vs frozen seed | 0.47 | 0.54 |
| vs Stockfish skill 0 | 0.06 | 0.07 |
| **TEST** human top-1, 5000 positions, legal-masked | 0.313 [0.301, 0.326] | 0.309 |
| Policy similarity to the seed on TEST (1 − JS) | 1 | 0.975 |
| Held-out puzzles, 751 (solved / move accuracy) | 0.097 / 0.269 | not measured: the report computes puzzles for the champion, which is the seed |

**Honest assessment**

Evolution produced **no statistically significant strength gain** in this budget.
- The best final member scores +0.046 on the re-benchmark. Its CIs overlap the seed's.
- Gating correctly refused to promote anything, so the published champion is unchanged. That is the "no regression" guarantee working.
- The KL anchor and the human loss did their job: test human top-1 moved by only −0.004 (inside the CI), and policy similarity to the human seed stayed at about 0.975.

Why the gain was small, from the run's own telemetry:
1. **Sparse reward.**
   - Only 1–9 of each member's 24 self-play games were decisive. The weak policy-only nets usually stalemate, repeat or hit `max_plies` even when far ahead. The seed draws 11 of 12 games against greedy-material.
   - The outcome-weighted policy gradient therefore had very little signal. Each member also took only ≤ 12 gradient steps on ~2–4k positions, most of them from drawn games.
2. **Measurement noise vs effect size.**
   - With 48 benchmark games per member, the 95% CI half-width is about ±0.13, and with 40 gating games a promotion needs a score of about 0.62.
   - Differences between members (0.42–0.52) sit inside that noise. The unchanged elite `g000-m00` lineage, re-measured on identical openings each generation, ranged from 0.438 to 0.521 purely from sampling noise.
3. **Compute.**
   - The machine was saturated by other jobs: about 170 positions/s per process against the ~2–4k positions/s design estimate for an idle CPU.
   - The run used about 1/10 of the default budgets (64 self-play games per member, 224 tournament games, 60 gating games, 8 members, 30 generations).

The most promising next steps are:
- larger self-play budgets;
- search self-play (`search_simulations > 0`), which yields dense visit-count targets instead of sparse outcomes;
- adjudicating clearly won positions (e.g. material ≥ +5 at `max_plies`) so that conversion is rewarded.

**Tests**: `cd ml && python -m pytest -q tests/core tests/selfplay tests/evolution tests/analysis`. The suite covers:
- encoder equality;
- 1,000+ mixed-agent games all legal (replayed);
- Elo MLE recovery on synthetic data and the Wilson interval;
- crossover refusing mismatched specs;
- the size of mutations relative to the weights, and hyperparameter bounds;
- elite checkpoints that are byte-identical across generations, and offspring inheritance;
- gating on real games (a heavy-noise challenger rejected; the seed accepted against a heavy-noise champion);
- killing the run process mid-generation, then resuming to completion;
- pause, resume, stop and resume again;
- the `EvolutionManager` interface end to end.
<!-- evolution:end -->
