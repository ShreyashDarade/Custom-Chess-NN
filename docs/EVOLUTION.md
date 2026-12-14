# Evolutionary training (Track B)

Track B improves the human-trained (Track A) network by population-based evolution: a population
of networks plays self-play games, takes a gradient step on its own games, is measured against
the rest of the population and a fixed benchmark pool, and is then selected, mutated and
recombined. A champion is replaced only when a challenger is significantly better head-to-head
and does not regress on the fixed benchmark. The network makes every move. Stockfish is only a
benchmark opponent and a measuring instrument.

Code is in `ml/src/chess_ml/`:

| Module | Role |
|---|---|
| `selfplay/game_batch.py` | Vectorised play of many concurrent games: one batched forward pass per network per step, refill as games end, python-chess terminations, max-plies adjudication, training-sample recording |
| `selfplay/agents.py` | `NeuralAgent` (temperature, Dirichlet noise, optional leaf-batched PUCT), `RandomAgent`, `GreedyMaterialAgent`, `StockfishAgent` |
| `selfplay/openings.py` | Popularity-weighted random walks through the human opening tree, with a curated fallback suite |
| `selfplay/trainer.py` | The per-member gradient step (loss below) |
| `selfplay/human_data.py` | Read-only views of the Track A npz shards (memory-mapped), plus exact legal-move masks rebuilt from planes |
| `selfplay/moves.py` | Lookup-table move to policy-index mapping, tested against `core.move_encoding` |
| `evolution/hyperparams.py` | Hyperparameter search space, sampling and mutation |
| `evolution/mutation.py` | Relative Gaussian weight noise and aligned per-tensor crossover |
| `evolution/rating.py` | Elo by Bradley–Terry MLE with 95% CIs, and the Wilson interval |
| `evolution/tournament.py` | Colour-balanced round robin and matches |
| `evolution/benchmark_pool.py` | The fixed opponent pool and the macro-averaged benchmark score with CI |
| `evolution/fitness.py` | Weighted, rank-normalised multi-objective fitness |
| `evolution/selection.py` | Elitism, CI-aware elimination, k-tournament parent selection |
| `evolution/gating.py` | The champion promotion rule |
| `evolution/run_store.py` | Run directory layout, atomic JSON, events, control file, retention |
| `evolution/workers.py` | Self-contained train, match and metrics jobs, run in-process or in a worker pool |
| `evolution/controller.py` | The generation loop |
| `evolution/manager.py` | `EvolutionManager`, the API used by the gRPC `TrainingService`, and `run_evolution_blocking` |
| `evolution/report.py` | Final held-out report. This is the only Track B code that reads `test.npz` or the held-out puzzles |
| `evolution/run.py` | CLI: `python -m chess_ml.evolution.run ...` |
| `analysis/` | Stockfish ACPL and blunder rate (engine pool), behavioural style statistics and JS divergence, puzzle accuracy |

## Algorithm

```
init:  seed baseline (seed vs the fixed pool, val top-1, puzzles)
       generation 0 = [exact seed copy] + (N-1) x (seed + relative weight noise, sampled hyperparameters)
loop per generation g:
  1 train       each NON-elite member: self-play games (member vs itself, both sides recorded)
                -> one pass of gradient steps on those games + human batches (loss below)
  2 tournament  round robin, tournament_games split evenly over the pairs; every opening line is
                played twice with colours swapped; openings vary per pairing
  3 benchmark   every member vs the FIXED pool on the run's FIXED opening suite
  4 metrics     human top-1 and similarity on a fixed val subset, tactical accuracy on the puzzle
                fitness split, Stockfish ACPL and blunder rate on a sample of the member's own moves
  5 fitness     Elo MLE (+95% CI) over tournament and benchmark games, anchored at seed = 1500;
                rank-normalised weighted fitness
  6 gating      best non-champion member vs champion over gating_games (fixed openings, both colours)
  7 selection   elites (top elite_count) survive unchanged; non-elites whose Elo CI reaches the elite
                cutoff also survive (capped so >= 1/3 of the population is new offspring); the rest is
                replaced by offspring of k-tournament-selected parents
  8 variation   offspring = parent checkpoint + relative weight noise + hyperparameter mutation;
                with enable_crossover, 30% of offspring first take per-tensor crossover of two parents
  9 persist     state.json + checkpoints (atomic); retention; stop on `generations` or `patience`
```

Elites keep their weights frozen and are re-evaluated. Their checkpoint in generation g+1 is a
byte copy of the one evaluated in generation g, so their fitness stays comparable across
generations. Learning accumulates along lineages: offspring inherit their parent's trained weights
and train further.

### Training loss (one member)

```
L = L_pg + w_v * L_value + w_h * L_human + w_kl * KL(pi_member || pi_seed)
```

- **L_pg**, pure-policy self-play (default): outcome-weighted policy gradient with a value
  baseline, `-(z - v(s)) * log pi(a|s)`. The softmax runs over the legal moves only, `z` is
  +1/0/-1 from the mover's point of view, and the advantage is clipped to ±2.
- **L_pg**, search self-play (`search_simulations > 0`): cross-entropy to the MCTS visit
  distribution, AlphaZero-style.
- **L_value**: WDL cross-entropy to the game result.
- **L_human**: cross-entropy to the human move plus 0.5 × WDL cross-entropy to the human game
  result, on random **train.npz** batches of half the self-play batch size. This preserves Track A.
- **KL anchor**: KL from the member's legal-move policy to the frozen seed's, on the self-play
  positions. This is what keeps the evolved network human-like.
- **Optimizer**: AdamW with the member's learning rate and weight decay, gradient clipping at 1.0,
  and one pass over the fresh self-play samples (`RunOptions.max_train_steps` caps it). A new
  optimizer is created every generation; optimizer state is not part of the genome.

### Genome and mutation

- **Weights**: every floating-point tensor gets `W += N(0,1) * std(W) * weight_noise_std * mutation_strength`.
  - Scaling by the tensor's own std makes the noise *relative*: about 0.5% per layer at the
    defaults, whatever the layer's scale.
  - LayerNorm and GroupNorm parameters are skipped.
  - Embeddings, the positional embedding and the [CLS] token get one tenth of the noise.
- **Hyperparameters** (`pb.Hyperparams`):

  | Gene | Range | Mutation |
  |---|---|---|
  | learning rate | 1e-5–3e-3 | log-normal |
  | weight decay | 1e-6–1e-2 | log-normal |
  | self-play temperature | 0.3–1.5 | log-normal |
  | Dirichlet alpha | 0.03–1 | log-normal |
  | exploration fraction | 0–0.5 | additive |
  | human, KL and value loss weights | 0.05–3, 0.01–2, 0.1–2 | log-normal |
  | batch size | {64, 128, 256, 512} | one step |
  | search simulations | — | ×2 or ×½, only when search is enabled |

  - Each gene mutates with probability 0.25 + 0.5 × strength.
  - The log-normal σ is 0.6 × strength.
  - Every change is logged as a `pb.MutationEvent`.
- **Crossover**:
  - Allowed only when both parents have equal `ModelSpec`s and every tensor has the same name,
    shape and dtype. Otherwise it raises `CrossoverError`, which is logged and falls back to
    mutation.
  - Each tensor is copied whole from one parent, chosen uniformly.
  - Weights are never averaged, because averaging networks that are not in a shared basin
    destroys both.

### Ratings and fitness

- **Elo**: Bradley–Terry maximum likelihood over every game a member played, both tournament and
  benchmark.
  - Draws count as half points.
  - Two virtual draws against the anchor level keep perfect scores finite.
  - The fit is Newton's method.
  - 95% CIs come from the inverse observed Fisher information. A parametric bootstrap is
    available as well.
  - The frozen seed (a fixed pool member) is anchored at **1500**, so Elo is comparable *across
    generations*.
- **Benchmark score**: the *macro* average of the per-opponent scores, so every opponent weighs
  the same. The CI uses the per-opponent binomial variances.
- **Fitness**:
  ```
  fitness(m) = Σ_k w_k · rank01_k(m) / Σ_k w_k
  ```
  - `rank01` is the member's average rank within the population on objective k, from 0 (worst)
    to 1 (best). Rank normalisation means a 300-Elo spread cannot drown a 0.02 accuracy
    difference.
  - Objectives that were not measured are dropped and the rest renormalised. For example, ACPL is
    dropped without Stockfish.
  - Lower-is-better objectives (ACPL, blunder rate) are inverted.
  - Default weights (`pb.FitnessWeights`, all-zero means defaults):

    | Objective | Weight |
    |---|---|
    | tournament_elo | 1 |
    | benchmark_score | 2 |
    | win_rate | 0.25 |
    | draw_rate | 0 |
    | acpl | 0.5 |
    | blunder_rate | 0.5 |
    | tactical_accuracy | 0.5 |
    | human_top1 | 0.5 |
    | human_similarity | 0.5 |
    | consistency | 0.5 |
- **Guards against overfitting a single opponent**:
  - The benchmark is macro-averaged.
  - `consistency = -std_o(score_m,o - mean_m' score_m',o)` penalises members whose gains come
    from one opponent.
  - Nothing is ever trained against the benchmark pool.

### Champion gating (no catastrophic regression)

The best-fitness member whose weights differ from the champion's plays the champion over
`gating_games`, on the run's fixed gating openings with both colours. It is promoted only if

1. the **Wilson 95% lower bound** of its score (draws = ½) is **> 0.5**, **and**
2. its fixed-benchmark score is **≥ champion benchmark − `min_promotion_margin`**.

Otherwise the champion is retained. The champion's benchmark estimate pools every evaluation of
its unchanged weights, which happens when it survives as an elite. Each promotion copies the
checkpoint to `champions/<member>.pt` and registers it in the `ModelRegistry` with
`source="evolution_champion"`, the run id, the generation, the Elo, the parent ids and the
metrics. Promotion never makes the champion the *default* model; that stays an explicit
`SetDefaultModel`. Patience counts consecutive generations without a promotion.

### Material adjudication

Policy-only networks often fail to convert a won position within `max_plies`, and scoring every such game as
a draw starves selection and value training of signal (most `evo-cpu-demo` games were draws). Every game
(self-play, tournament, benchmark, gating) is therefore adjudicated in `selfplay/game_batch.py`:

- one side **10+ pawns of material ahead** after ply 30 wins immediately (`termination = "adjudication"`);
- at the ply limit, one side **3+ pawns ahead** wins; otherwise the limit is a draw (`"max_plies"`).

Benchmark scores of runs before and after this change are not comparable.

### Weight soup of the winners (`evolution/soup.py`)

After a run, `python -m chess_ml.evolution.soup artifacts/runs/<run_id>` combines the members that won:

1. **Candidates**: every distinct set of weights whose fixed-benchmark score beat the seed's, ranked by benchmark
   score and then tournament Elo. All members descend from the same seed, so their tensors line up and can
   be averaged. A different architecture is never mixed in.
2. **Greedy soup** (Wortsman et al., 2022): start from the best candidate and add each next one to the uniform
   average only if the validation score does not drop. The validation score is fitness-split puzzle accuracy
   plus `val.npz` human top-1, which is deterministic and never touches the test split or the held-out puzzles.
3. **It has to win**: the soup plays the run's champion head to head (`--h2h-games`, both colours, fixed
   openings) and the fixed benchmark pool. It goes through the same gate as any challenger: Wilson 95% lower
   bound > 0.5 and no benchmark regression. Only then is it registered (`evo-soup-<run_id>`, never made
   the default automatically).
4. Held-out TEST top-1 and held-out puzzle accuracy are reported for the record and never used for a decision.

The report is written to `artifacts/runs/<run_id>/soup/soup_report.json`.

## Data hygiene

| Data | Used for | Where |
|---|---|---|
| `train.npz` | human loss in the gradient step | `workers._human_train`, which loads only `train.npz` |
| `val.npz` | fixed seeded subset (2000 positions, seed 1234) for `human_top1` and `human_similarity` fitness | `workers.human_eval_set`, which loads only `val.npz` |
| `test.npz` | **never during evolution**; final reporting only | `evolution/report.py` |
| puzzles | split by `sha1(id)[0] % 2`: `fitness` for the fitness metric (first 300 by id), `heldout` for reporting only | `analysis/puzzle_metrics.py` |
| benchmark pool | random, greedy-material, frozen seed, Stockfish skill 0 (2000 nodes) when available. Fixed for the run, never trained against: self-play is member-vs-member only | `evolution/benchmark_pool.py` |

The three human splits are player-disjoint (`dataset_manifest.json`). Val and test positions
store no FEN, so `selfplay.human_data.board_from_planes` rebuilds the side-to-move-oriented
position, which is an exact chess symmetry, to get exact legal-move masks. Human top-1 is
therefore legal-masked.

## Reliability

- **Process isolation**: each run is a `multiprocessing` *spawn* child of the gRPC server
  (`EvolutionManager`). Inside it, the expensive phases can fan out to a spawn process pool
  (`RunOptions.workers`). Jobs are pure functions of picklable arguments: checkpoint paths,
  opening lines, and RNG keys derived from `(seed, generation, phase, shard)`.
- **Durability**:
  - `state.json`, `status.json` and checkpoints are written atomically (temp file + `os.replace`).
  - Each phase records its results in `state.json` before the next phase starts.
  - The train phase records each member as it finishes.
  - A trained checkpoint replaces the old one only after its gradient step completes.
- **Resume**: a run in any state except `completed` resumes from the last completed phase (or
  member). On startup the manager marks runs whose process is gone as `interrupted`.
- **Control**: pause, stop and save go through `control.json`. The child checks it between
  phases, between game-batch steps (every ~0.5 s) and inside workers.
  - Pause blocks in place without losing in-flight work.
  - Stop discards the unfinished phase and leaves the run resumable.
  - Save forces a `state.json` snapshot and a `run_state` checkpoint record.
- **Events**: `events.jsonl` holds `pb.RunEvent` lines (`status`, `member_updated`,
  `match_batch`, `generation_complete`, `champion_changed`, `log`). `EvolutionManager.events()`
  tails the file and yields the current status first.
- **Retention**: keeps every champion (`champions/`), every elite, and the last two generations'
  member checkpoints.

## Defaults (laptop CPU)

| Field | Default | Note |
|---|---|---|
| population_size | 8 | |
| generations | 30 | 0 = open-ended, stop on patience |
| tournament_games | 224 | 28 pairs × 8 |
| selfplay_games_per_member | 64 | |
| benchmark_games | 40 | split evenly over the pool, both colours |
| gating_games | 60 | Wilson LB > 0.5 needs a score of about 0.62 |
| elite_count | 2 | |
| tournament_size | 3 | |
| mutation_strength | 0.5 | |
| weight_noise_std | 0.01 | relative |
| learning_rate | 2e-4 | |
| human_loss_weight | 0.5 | |
| kl_anchor_weight | 0.2 | |
| patience | 4 | |
| max_plies | 240 | |
| parallel_games | 64 | |
| search_simulations | 0 | |
| min_promotion_margin | 0.02 | |
| enable_crossover | true | |
| use_stockfish_metrics | true | |

In `EvolutionConfig`, 0 or "" means "use the default" (`evolution/config.py`). Exceptions:
`generations` (0 = open-ended), `search_simulations`, and the booleans, which are literal. The
`seed` is random when 0 and recorded in the run's config.

Internal options (`RunOptions`, stored in `state.json`):
- play conditioning: Elo 1900, balanced personality, 10+5 clock
- evaluation temperature: 0.2
- book plies: ≤ 8 for evaluation, ≤ 6 for self-play
- metric subsets: 2000 val positions, 300 fitness puzzles, 40 ACPL moves at depth 8
- Stockfish: skill levels `(0,)` at 2000 nodes
- crossover probability: 0.3
- `workers`: 0 means auto, 1 means everything in-process
- `worker_torch_threads`: 1

**Threading.** Small-batch inference with several intra-op threads is *slower* than one thread on
a busy CPU. Measured on the shared 12-core development machine: 156 positions/s with 1 thread, 28
positions/s with 3 threads at batch 64. Scale out with worker processes instead of torch threads.
`RunOptions.workers` defaults to `min(4, cores // 3)`, and both the run process and every worker
use 1 torch thread unless `CHESS_ML_TORCH_THREADS` is set.

## How to run

```bash
# programmatic / gRPC: EvolutionManager(settings, registry).start(config)   (TrainingService.StartEvolution)

# CLI (blocking, in-process; writes artifacts/runs/<run_id>/ and a held-out report at the end)
cd ml
python -m chess_ml.evolution.run --population 6 --generations 5 --workers 4 \
    --selfplay-games-per-member 16 --tournament-games 60 --benchmark-games 32 --gating-games 40
python -m chess_ml.evolution.run --resume <run_id>          # continue an interrupted/stopped run
python -m chess_ml.evolution.report artifacts/runs/<run_id> --rebenchmark-games 120 --workers 4

# tests
python -m pytest -q tests/core tests/selfplay tests/evolution tests/analysis
```

## Results

The full table, throughput, phase timings and the held-out comparison are in the "Evolution"
section of [BENCHMARKS.md](BENCHMARKS.md). Run `evo-cpu-demo` used 6 members, 6 generations and
3,060 games in 26 minutes on a saturated 12-thread CPU.
- The machinery worked end to end: self-play, training, tournaments, the fixed benchmark,
  metrics, gating, selection, mutation and crossover, and checkpoints.
- **No member was significantly stronger than the seed.** The best final member scored 0.484
  [0.416, 0.553] against the seed's 0.438 [0.369, 0.506] on a 160-game re-benchmark.
- Gating therefore kept the seed as champion. Human-likeness was preserved: TEST top-1 was 0.309
  vs 0.313, and policy similarity to the seed was 0.975.
- The causes, analysed there, were sparse self-play reward (the policy-only nets rarely convert,
  so most games are draws), small budgets relative to the measurement noise, and a CPU shared
  with other jobs.

### Run `run-20261213-002059-10c9` ("win-10k"): win-focused fitness, adjudication, greedy soup

Setup: 8 members, 10 generations, policy-only self-play (48 games per member per generation), seeded from
`human-transformer-v1`; fitness weights tournament Elo 2, benchmark 3, win rate 1, human metrics 0.5 each;
material adjudication on. The run had 7,536 games and 39 networks, on a CPU shared with another training job.

- Each generation's best member scored about 0.70 on the fixed benchmark against the seed's 0.55 [0.44, 0.66].
  Head to head against the seed, though, the gated challengers scored 0.37–0.56 over 80 games. **No promotion**,
  and the seed stayed champion.
- **Greedy soup**: 19 members beat the seed's benchmark. The greedy procedure accepted 4 (g008-m05, g007-m06,
  g000-m01, g009-m06), which raised the validation score from 0.407 (seed) to 0.423 (puzzles 0.087 vs 0.070,
  val top-1 0.336 vs 0.337).
  - Head to head vs the champion (the seed) over 200 games: +91 =16 −93, score **0.495 [0.426, 0.564]**.
  - Benchmark 0.584 [0.534, 0.635] vs the champion's 0.622 [0.565, 0.678].
  - The gate rejected it, and nothing was registered.
  - Held-out record (not used for any decision): TEST top-1 0.307 vs 0.313, held-out puzzles 0.095 vs 0.097.
- Conclusion: with policy-only self-play and a few gradient steps per member per generation, selection
  mostly picks up evaluation noise. A 10× larger budget of the same method would most likely give the same
  answer. Strength has to come from better training signal instead: far more human data (Track A v2) and
  search self-play, whose policy targets are the MCTS visit distribution.

### Run `run-20261213-031522-4252` ("search-selfplay"): AlphaZero-style targets from a stronger seed

Setup: seeded from `human-transformer-v2` (trained on 1.23M human positions). 6 members, 8 generations,
32 self-play games per member per generation with 32-simulation MCTS. The policy is trained on the search
visit distributions; evaluation and benchmark games use the raw policy, with no search. 100 gating games.
Fitness weights as in win-10k. The run took 30.5 min on an otherwise idle CPU: 4,496 games, 30 networks.

- The seed's baseline benchmark was 0.677 [0.569, 0.785]. Per-generation mean benchmark was 0.63–0.69, with
  no upward trend.
- Gating, best challenger vs champion over 100 games, by generation: 0.520, 0.460, 0.530, 0.500, 0.505, 0.370,
  0.455, 0.480. **No promotion**, and the seed (v2) stayed champion.
- **Greedy soup**: 4 ingredients (g007-m05, g006-m02, g003-m04, g005-m04).
  - Validation score 0.489 vs the seed's 0.498 (val top-1 0.376 vs 0.385; puzzles 0.113, the same as the seed).
  - Head to head vs the seed over 200 games: +97 =7 −96, score **0.502 [0.434, 0.571]**.
  - Benchmark 0.663 vs 0.675. Rejected, and nothing was registered.
  - Held-out record (not used for any decision): TEST top-1 0.350 vs 0.360, held-out puzzles 0.119 vs 0.124.
- **What did move strength: more human data.** `human-transformer-v2` against `human-transformer-v1`, 200
  colour-balanced games on the run's opening book: +132 =16 −52, score **0.700 [0.633, 0.759]**, about +150 Elo.
  Fixed benchmark over 160 games: v2 0.706 [0.652, 0.761] vs v1 0.553 [0.502, 0.604]. Against Stockfish
  skill 0: v2 0.300, v1 0.175.
- Why search self-play did not help at this budget: each member sees about 32 games × ~100 plies ≈ 3k search
  targets per generation, while the seed was fitted to 1.23M human positions. The KL anchor to the seed keeps
  the update small, and 32 simulations on a 0.65M-parameter net give targets only slightly sharper than the
  prior. A real gain would need orders of magnitude more search games, which means a GPU or a much longer run.
  It would likely also need a larger network.
