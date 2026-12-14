# Licensing and hardware requirements of top chess engines (for a laptop-CPU "teacher" engine)

Research date: 2026-12-13. Licence data was pulled live from the GitHub REST API (`api.github.com/repos/<owner>/<repo>` → `license.spdx_id`) on 2026-12-13. Stockfish option and calibration details come from the Stockfish master source (`src/engine.cpp`, `src/search.h`, `src/uci.cpp`) and the official Stockfish wiki (git clone of `Stockfish.wiki`), both read on 2026-12-13.

## Comparison table (summary; details and sources in the sections below)

| Engine | Licence | Cost | CPU/GPU | Rating / status (CCRL 40/15, computed 2026-12-11, 4CPU, "equivalent to 40 moves in 15 min on i7-4770k") | Can it be bundled in a self-built app? |
|---|---|---|---|---|---|
| Stockfish 18 (19 released 2026-09-05) | GPL-3.0 | Free | CPU only (NNUE). No GPU needed | #1, 3648 (SF18) | Yes, if you ship the licence and source (or a pointer to it) |
| PlentyChess 7.0.0 | GPL-3.0 | Free | CPU (NNUE) | #4–5, 3641 | Yes, GPL obligations apply |
| Reckless 0.9.0 | AGPL-3.0 | Free | CPU (NNUE, Rust) | #3, 3643 | Yes, AGPL obligations apply (stricter if it runs as a network service) |
| Torch v4d | Closed source, Chess.com | Free only inside chess.com analysis | n/a (no public binary documented) | #7, 3639 | No. No public standalone UCI release is documented |
| Obsidian 16.0 | GPL-3.0 | Free | CPU (NNUE) | #12, 3635 | Yes, GPL. Repo last pushed 2025-10-16 |
| Stormphrax 8.0.0 | GPL-3.0 | Free | CPU | #13–14, 3634 | Yes, GPL |
| Alexandria 9.0.0 | GPL-3.0 | Free | CPU | #13–14, 3634 | Yes, GPL |
| Caissa 2.0 | **MIT** | Free | CPU (NNUE) | #15–16, 3631 | Yes, the most permissive top engine (keep the copyright notice) |
| Viridithas 20.0.0 | AGPL-3.0 | Free | CPU | #15–16, 3631 | Yes, AGPL |
| Integral v8 | **No licence file** in the repo | Free source | CPU | #8–9, 3637 | Unclear. No licence means no redistribution rights by default |
| Berserk | GPL-3.0 | Free | CPU (NNUE) | Not in the top 16 extract | Yes, GPL |
| Lc0 v0.32.1 | GPL-3.0 (code); network licence not found | Free | GPU strongly preferred. CPU builds exist (DNNL, OpenBLAS) | Not in the CCRL 40/15 top 16 extract | Yes for the code under GPL. Network licence unverified |
| Dragon 3.3 (Komodo) | Proprietary, commercial | $74.98 (official page, 2023 release) | CPU (NNUE) | Not in the top 16 extract | No, not without a commercial agreement |
| Triumviratus, Gaia, pawnocchio, Coda, Cinder, Hobbes | Not checked | — | — | #2, #6, #4–5, #8–9, #10–11, #10–11 | Not researched (see Gaps) |

## Key Question 1: Licences and what they mean for bundling a binary or generating training labels

### Takeaway
Almost every top open engine is GPL-3.0 (Stockfish, PlentyChess, Obsidian, Berserk, Stormphrax, Alexandria, Lc0) or AGPL-3.0 (Reckless, Viridithas). Caissa (MIT) and Patricia (MIT) are the permissive exceptions. Torch is closed and available only inside chess.com, and Dragon is a paid commercial product, so neither can be bundled. A GPL engine can be shipped with an app if you include the licence and its source. Running it as a separate UCI subprocess is the usual way to keep your own app code separate. No engine licence found restricts using its *output* (evaluations) as training data. The one data-licence wrinkle: Stockfish's NNUE nets were trained partly on Lc0 data released under ODbL.

### Cited Findings
- Stockfish: GPL-3.0 (spdx `GPL-3.0`). The repo was last pushed 2026-12-12, and the latest release is "Stockfish 19" (tag `sf_19`, published 2026-09-05) — [GitHub API: official-stockfish/Stockfish](https://api.github.com/repos/official-stockfish/Stockfish), [releases/latest](https://api.github.com/repos/official-stockfish/Stockfish/releases/latest)
- Stockfish README: "you are free to do almost exactly what you want with the program, including distributing it among your friends, making it available for download from your website, selling it (either by itself or as part of some bigger software package)… The only real limitation is that whenever you distribute Stockfish in some way, you MUST always include the license and the full source code (or a pointer to where the source code can be found) to generate the exact binary you are distributing. If you make any changes to the source code, these changes must also be made available under GPL v3." — [Stockfish README](https://github.com/official-stockfish/Stockfish/blob/master/README.md)
- Stockfish README also states that its neural-net training used data from the Leela Chess Zero project, "which is made available under the Open Database License (ODbL)". Binary distributions have the NNUE file embedded — [Stockfish README](https://github.com/official-stockfish/Stockfish/blob/master/README.md)
- Lc0 code: GPL-3.0. Latest release v0.32.1 (2025-11-23) — [GitHub API: LeelaChessZero/lc0](https://api.github.com/repos/LeelaChessZero/lc0), [releases/latest](https://api.github.com/repos/LeelaChessZero/lc0/releases/latest)
- Lc0 training data is released under the Open Database License (ODbL), with individual contents under the Database Contents License (DbCL) — [lczero.org blog, "The importance of open data" (2021)](https://draft.lczero.org/blog/2021/06/the-importance-of-open-data)
- The `lczero-training` repo's licence is reported by GitHub as `NOASSERTION` (not a standard SPDX licence) — [GitHub API: LeelaChessZero/lczero-training](https://api.github.com/repos/LeelaChessZero/lczero-training)
- Berserk: GPL-3.0, last pushed 2026-12-12 — [GitHub API: jhonnold/berserk](https://api.github.com/repos/jhonnold/berserk)
- Obsidian: GPL-3.0, last pushed 2025-10-16 — [GitHub API: gab8192/Obsidian](https://api.github.com/repos/gab8192/Obsidian)
- Caissa: **MIT**, last pushed 2026-11-21 — [GitHub API: Witek902/Caissa](https://api.github.com/repos/Witek902/Caissa)
- PlentyChess: GPL-3.0, last pushed 2026-12-12 — [GitHub API: Yoshie2000/PlentyChess](https://api.github.com/repos/Yoshie2000/PlentyChess)
- Reckless: **AGPL-3.0** — [GitHub API: codedeliveryservice/Reckless](https://api.github.com/repos/codedeliveryservice/Reckless)
- Viridithas: **AGPL-3.0** — [GitHub API: cosmobobak/viridithas](https://api.github.com/repos/cosmobobak/viridithas)
- Stormphrax: GPL-3.0; Alexandria: GPL-3.0 — [GitHub API: Ciekce/Stormphrax](https://api.github.com/repos/Ciekce/Stormphrax), [GitHub API: PGG106/Alexandria](https://api.github.com/repos/PGG106/Alexandria)
- Integral: GitHub reports no licence, and the repo root listing contains no LICENSE file — [GitHub API: aronpetko/integral](https://api.github.com/repos/aronpetko/integral), [repo contents](https://api.github.com/repos/aronpetko/integral/contents/)
- Patricia (a deliberately aggressive engine, not top-10): MIT — [GitHub API: Adam-Kulju/Patricia](https://api.github.com/repos/Adam-Kulju/Patricia)
- Torch: "close source without public release as a standalone chess engine". Authors include Andrew Grant (Ethereal), Finn Eggers and Kim Kåhre (Koivisto), Jay Honnold (Berserk), and Michael Whiteley and Dietrich Kappe (Dragon). It has been available in chess.com analysis since 2023-10-18. In June 2024 development was refocused on being a chess.com power tool rather than on Elo strength — [Chessprogramming wiki: Torch](https://www.chessprogramming.org/Torch)
- Torch is accessed through chess.com's Analysis engine dropdown, in a "lighter, faster" mini-network version and a full version — [Chess.com news: Torch available on Chess.com](https://www.chess.com/news/view/torch-engine-available-on-chesscom)
- A Picochess mailing-list post says Torch "is not released to the public as a UCI engine" — [Google Groups picochess](https://groups.google.com/g/picochess/c/H5aZR3x8ayI)
- Dragon 3.3 (released 2023-10-04) is sold at $74.98 on the official page, which says subscription plans are no longer offered (from the search-result summary; a direct fetch of the page returned 404 on 2026-12-13) — [komodochess.com Dragon 3.3](https://komodochess.com/dragon-3.3.htm)

### Inferences
- **For bundling in a personal or self-hosted app, Stockfish is legally simple.** Ship the unmodified official binary with `Copying.txt` and a link to the exact source tag, and talk to it over UCI as a separate process. GPL obligations apply only when you *distribute* the binary. Purely private use on your own laptop triggers no distribution obligations. (General reading of GPL-3.0 plus the README text; not legal advice.)
- An app that loads an engine as a separate process via UCI is generally treated as "aggregation", not a derivative work. If you link engine code into your app instead (for example compiling Stockfish as a library), the GPL would likely extend to your app. This is standard GPL interpretation, not a statement from any engine project.
- AGPL engines (Reckless, Viridithas) add a source-offer obligation if users interact with a modified version over a network. That matters for a self-hosted web app, but not if you run the unmodified binary.
- If a permissive licence matters (for example a closed-source app later), Caissa (MIT) is the strongest permissive engine on the CCRL list (3631, about 17 Elo below Stockfish 18 in this compressed top band).
- **Engine output as training labels:** none of the GPL, AGPL or MIT licences cover program output that does not contain the program itself, and no engine project page found restricts using evaluations for training. Lc0 *training data* is ODbL (share-alike for derived databases), and that would matter only if you redistribute a database derived from Lc0's data.

### Gaps
- The licence of Lc0 *network weights* (as opposed to code and training data) was not found on the best-nets page, the FAQ, or in search results.
- The licences of Triumviratus (#2), Gaia (#6), pawnocchio, Coda, Cinder and Hobbes were not checked (out of tool-call budget).
- No authoritative source was found on whether Torch was ever released as a public binary, even though CCRL lists "Torch v4d". The CCRL entry suggests testers had access to a binary. Treat Torch as unavailable for bundling.
- Dragon's EULA terms (number of machines, redistribution) were not retrievable. The official page returned 404 to the fetcher.

## Key Question 2: Hardware — CPU-only viability, and what Lc0 loses without a GPU

### Takeaway
All the alpha-beta + NNUE engines (Stockfish, PlentyChess, Obsidian, Berserk, Caissa and the rest) are CPU-only by design and need no GPU. Lc0 runs on CPU (Windows release builds `cpu-dnnl` and `cpu-openblas`), but the project itself says it is "significantly slower than on a modern GPU". Only its Small and Medium nets are listed as suitable for CPU. No measured Elo for Lc0-CPU versus Lc0-GPU was found.

### Cited Findings
- Lc0 FAQ: "Yes, Lc0 can run on CPUs, but it will be significantly slower than on a modern GPU. There are specific CPU-only builds available (such as BLAS or DNNL)." The FAQ also says "Stockfish is considered to be slightly stronger than Lc0", depending on hardware and testing conditions — [lczero.org FAQ](https://lczero.org/play/faq/)
- Lc0 v0.32.1 Windows release assets: `windows-cpu-dnnl`, `windows-cpu-openblas`, `windows-onnx-dml` (DirectML; any DX12 GPU or iGPU), `windows-onnx-trt`, and CUDA/cuDNN builds — [GitHub API: lc0 releases/latest](https://api.github.com/repos/LeelaChessZero/lc0/releases/latest)
- Lc0 best-nets page: only the Medium net (512 filters × 15 blocks, 140–150 MB file) and the Small net (256 × 10, 30–40 MB) are marked "GPU/CPU". The Large and Very Large nets are GPU-only. Very Small nets (≤128 filters) are for "Sparring vs. Humans". Advice: "the largest network compatible with your hardware is recommended" — [lczero.org best nets](https://lczero.org/dev/wiki/best-nets-for-lc0/)
- Forum data point (not a controlled benchmark): a 128x10 net ran at about 22,122 nps on a GTX 1650 (CUDA) versus about 2,476 nps on an integrated Vega GPU via OpenCL. In laptops, the CPU and iGPU share one TDP budget — [TalkChess thread](https://talkchess.com/viewtopic.php?p=909342)
- Stockfish FAQ: on Intel 12th-gen and later hybrid CPUs, "your operating system can mistakenly run Stockfish on the slower E-cores, which significantly reduces the engine speed". It suggests raising the process priority or setting affinity to P-cores — [Stockfish wiki FAQ](https://github.com/official-stockfish/Stockfish/wiki/Stockfish-FAQ)
- Stockfish FAQ: NNUE "can run at under half the speed of earlier non-NNUE Stockfish on the same hardware". It also advises picking a binary that matches the CPU instruction set (for example AVX2), because a generic build "can make the engine much slower" — [Stockfish wiki FAQ](https://github.com/official-stockfish/Stockfish/wiki/Stockfish-FAQ)
- Stockfish `Threads`: "For best performance, set this equal to the number of CPU cores available." Set `Hash` after `Threads` — [Stockfish wiki: UCI & Commands](https://github.com/official-stockfish/Stockfish/wiki/UCI-Protocol-and-Stockfish-Commands)
- Stockfish threading data: 1 → 8 threads gave "about 83% scaling efficiency (327 / (327 + 66))" in one test. Lazy SMP efficiency drops as threads increase, but improves with larger node budgets — [Stockfish wiki: Useful data](https://github.com/official-stockfish/Stockfish/wiki/Useful-data)

### Inferences
- On an i5-1334U (2 P-cores + 8 E-cores, 12 threads, Iris Xe iGPU), Lc0 would run on either the DNNL/OpenBLAS CPU build or the `onnx-dml` iGPU build. Both are probably an order of magnitude or more below a discrete GPU (consistent with the 22k vs 2.5k nps iGPU forum figure). With the Small or Medium net, Lc0 would very likely be much weaker per second than Stockfish on the same chip. This is an inference: no measured Elo was found.
- For label generation, running many single-thread Stockfish instances in parallel (one position each) is more efficient than one multi-threaded search, because Lazy SMP loses efficiency with more threads at small node budgets (see the "equivalent nodestime" section of Useful-data). On a hybrid CPU, the E-core instances will run slower. Budget by nodes, not by time, so labels stay consistent across cores.

### Gaps
- No published nps figures for Lc0 on an i5-1334U or a similar U-series CPU with DNNL, OpenBLAS or onnx-dml.
- No measured Elo difference between Lc0 on CPU and on GPU at equal time.
- No published Stockfish nps figure for the i5-1334U specifically.

## Key Question 3: Most strength per CPU second on a laptop, and Stockfish strength at low node, depth or time budgets

### Takeaway
At the top of CCRL 40/15 (computed 2026-12-11), the 16 best engines lie within 17 Elo of each other (3648 to 3631). That spread is within the noise for teacher purposes. Stockfish is #1, and it is the best-documented, best-maintained and most widely available engine, so it gives the most strength per CPU second that you can actually obtain and ship. Stockfish publishes Elo-versus-depth data. Third-party data gives roughly 300 Elo per node doubling at very low node counts, falling to about 90 per doubling at around 1–2M nodes.

### Cited Findings
- CCRL 40/15 top (4CPU, computed 2026-12-11): Stockfish 18 3648; Triumviratus 8.0 3646; Reckless 0.9.0 3643; PlentyChess 7.0.0 3641; pawnocchio 2.0.1 3641; Gaia 4.4.3 3640; Torch v4d 3639; Coda 0.9.4 3637; Integral v8 3637; Cinder 0.6.1 3636; Hobbes 4.0 3636; Obsidian 16.0 3635; Alexandria 9.0.0 3634; Stormphrax 8.0.0 3634; Caissa 2.0 3631; Viridithas 20.0.0 3631 — [CCRL 40/15](https://computerchess.org.uk/ccrl/4040/)
- Stockfish Elo gain per extra ply of fixed depth (from the official wiki): d2 vs d1 +170; d5 vs d4 +109; d8 vs d7 +191; d10 vs d9 +162; d12 vs d11 +89; d14 vs d13 +76; d16 vs d15 +54; d18 vs d17 +52 (±7–14) — [Stockfish wiki: Useful data, "Elo gain from depth increase"](https://github.com/official-stockfish/Stockfish/wiki/Useful-data)
- Elo cost of MultiPV at equal time (SF 15.1, 60s+0.6s): MultiPV 2 −97, 3 −157, 4 −199, 5 −235 — [Stockfish wiki: Useful data](https://github.com/official-stockfish/Stockfish/wiki/Useful-data)
- At *fixed depth 18*, MultiPV instead gains Elo (MultiPV 2 +46, 5 +64), because it searches more — [Stockfish wiki: Useful data](https://github.com/official-stockfish/Stockfish/wiki/Useful-data)
- Hash: the wiki's data "suggests that keeping the average hashfull below 30% is best to maintain strength" — [Stockfish wiki: Useful data](https://github.com/official-stockfish/Stockfish/wiki/Useful-data)
- Elo from speed-ups (small, <~5%): Elo_stc ≈ 2.10 × speedup%, Elo_ltc ≈ 1.43 × speedup% — [Stockfish wiki: Useful data](https://github.com/official-stockfish/Stockfish/wiki/Useful-data)
- Fixed-node scaling (third-party compilation of Stockfish-style tests): about 303 Elo for 4k vs 2k nodes per move, falling to about 93 Elo for 2048k vs 1024k nodes. The post calls the common "70 Elo per doubling" rule "forum wisdom" — [LessWrong: "A closer look at chess scalings into the past"](https://www.lesswrong.com/posts/4MLBK7iCW3vYd93Mn/a-closer-look-at-chess-scalings-into-the-past)
- In one fixed-node pool, Stockfish 16.1 at 2048 nodes was rated 858.5 and at 4096 nodes 1176.0. Those ratings are relative to that pool's anchor, not to human or CCRL Elo — [TalkChess](https://talkchess.com/viewtopic.php?p=987553) (forum source; treat as indicative)
- The Stockfish wiki treats 60+0.6 Mnodes/game as "somewhat similar to our usual LTC at 60+0.6s/game, if we assume 1Mnps" — [Stockfish wiki: Useful data](https://github.com/official-stockfish/Stockfish/wiki/Useful-data)

### Inferences
- The top-16 Elo spread (17 points at 4 threads, long time control) is too small to justify anything other than Stockfish as the default teacher. Stockfish adds bundling clarity, the most documentation, active development (Stockfish 19 released 2026-09-05; repo pushed 2026-12-12), and built-in WDL output. Caissa is the fallback if an MIT licence is required.
- The marginal Elo per extra ply falls to about 50–60 per ply above depth 15. A fixed depth of around 12–16 (or a fixed node budget in the 10^5–10^6 range, single thread) is probably a sensible cost/quality point for bulk labels on a laptop. This is an inference from the depth table and the node-scaling data, not a published recommendation.
- Use MultiPV=1 for "best move" labels at a fixed time. If you need top-k move labels, compare at fixed depth/nodes, and accept that MultiPV costs strength at equal time.

### Gaps
- No authoritative, current (Stockfish 17/18/19) Elo-versus-nodes curve anchored to CCRL or human ratings was found. Fixed-node ratings are pool-relative.
- No laptop-specific Stockfish Elo or nps data for an i5-1334U.
- CCRL 40/15 lists Stockfish 18, not Stockfish 19. Whether SF19 has been tested on this list yet was not verified.

## Key Question 4: Stockfish options for teacher and benchmark roles (UCI_LimitStrength/UCI_Elo, UCI_ShowWDL, Skill Level)

### Takeaway
`UCI_Elo` ranges from 1320 to 3190. It only takes effect with `UCI_LimitStrength=true`, and it is mapped internally to a `Skill Level` from 0 to 19. The current wiki says it is calibrated at 120s+1s and anchored to CCRL 40/4. The source-code comment says it is anchored to CCRL *Blitz* via games against the Stash engine. `UCI_ShowWDL` outputs W/D/L per mille from a fitted logistic model. The model was fitted to fishtest LTC self-play (60+0.6s) and depends on material count. It describes engine-vs-engine outcomes, not human ones.

### Cited Findings
- Option ranges (master `src/engine.cpp`): `Skill Level` default 20, min 0, max 20; `UCI_LimitStrength` default false; `UCI_Elo` from `Skill::LowestElo` (1320) to `Skill::HighestElo` (3190); `UCI_ShowWDL` default false; `MultiPV` 1..MAX_MOVES; `nodestime` 0..10000; `Threads` default 1; `Hash` default 16 MB — [Stockfish src/engine.cpp](https://github.com/official-stockfish/Stockfish/blob/master/src/engine.cpp), [src/search.h](https://github.com/official-stockfish/Stockfish/blob/master/src/search.h)
- Source comment (`src/search.h`): "If we have a UCI_Elo, we convert it to an appropriate skill level, anchored to the Stash engine. This method is based on a fit of the Elo results for games played between Stockfish at various skill levels and various versions of the Stash engine. Skill 0 .. 19 now covers CCRL Blitz Elo from 1320 to 3190, approximately." The mapping is the cubic `level = clamp(((37.2473e − 40.8525)e + 22.2943)e − 0.311438, 0, 19)`, where e = (UCI_Elo − 1320)/(3190 − 1320) — [Stockfish src/search.h](https://github.com/official-stockfish/Stockfish/blob/master/src/search.h)
- Wiki: `UCI_Elo` "has been calibrated at a time control of 120s+1s and anchored to CCRL 40/4. It takes precedence over Skill Level if both are set." — [Stockfish wiki: UCI & Commands](https://github.com/official-stockfish/Stockfish/wiki/UCI-Protocol-and-Stockfish-Commands)
- The original calibration commit (vondele, a08b8d4) README diff reads "calibrated at a time control of 120s+1.0s and anchored to +- 100 Elo to CCRL Blitz" — [Stockfish commit a08b8d4](https://github.com/official-stockfish/Stockfish/commit/a08b8d4e9711c2)
  - Note: the wiki says "CCRL 40/4", while the code comment and commit say "CCRL Blitz". CCRL's Blitz list was historically the 40/4 list, so these likely refer to the same list.
- How the weakening works: Stockfish "first identifies at least 4 candidate moves" (MultiPV forced to at least 4). It applies "a randomized bias to the scores of the slightly worse moves", and picks the move at `depth = 1 + int(Skill Level)`. The wiki's graph shows the internal mapping running from about 1347 Elo at level 0 to about 3212 at level 19 — [Stockfish wiki FAQ: How do Skill Level and UCI_Elo work](https://github.com/official-stockfish/Stockfish/wiki/Stockfish-FAQ); code: weakness = 120 − 2·level, and the PRNG is seeded from the clock ("non-deterministic") — [src/search.cpp](https://github.com/official-stockfish/Stockfish/blob/master/src/search.cpp)
- `UCI_ShowWDL`: "show approximate WDL statistics… These WDL numbers model expected game outcomes for a given evaluation and game ply for engine self-play at fishtest LTC conditions (60+0.6s per game)." — [Stockfish wiki: UCI & Commands](https://github.com/official-stockfish/Stockfish/wiki/UCI-Protocol-and-Stockfish-Commands)
- WDL model in code: win rate = 1/(1+exp((a − eval)/b)), where a and b are cubic polynomials in material (pawn 1, knight/bishop 3, rook 5, queen 9), clamped to [17, 78] and anchored at 58. It "fits the LTC fishtest statistics rather accurately". The displayed cp is normalised so that 100 cp = `a`, meaning a 50% win probability — [Stockfish src/uci.cpp](https://github.com/official-stockfish/Stockfish/blob/master/src/uci.cpp); model repo: [official-stockfish/WDL_model](https://github.com/official-stockfish/WDL_model)
- Wiki: "a 1.0 pawn advantage being a 0.5 (that is 50%) win probability… These curves are for SF15.1 (Dec 2022)" and "are expected to evolve" — [Stockfish wiki FAQ](https://github.com/official-stockfish/Stockfish/wiki/Stockfish-FAQ)

### Inferences
- For a *teacher* (labels), keep `Skill Level` = 20 and `UCI_LimitStrength` = false. Record `cp`/`mate` plus `wdl` (UCI_ShowWDL=true). Stockfish-normalised cp maps cleanly to win probability, which is a good regression target.
- For a *benchmark opponent*, `UCI_Elo` is a reasonable ladder from 1320 to 3190. Its scale is engine-list Elo (CCRL Blitz at about 120+1), not FIDE or Lichess human Elo. Because move selection is randomised, results are noisy, so many games are needed per data point. Strength also depends on the time per move given.
- WDL values describe Stockfish-vs-Stockfish outcomes at LTC. They will overstate the draw rate and understate decisive results for human or amateur games.

### Gaps
- No official mapping from `UCI_Elo` to human (FIDE, Lichess, chess.com) ratings was found.
- The calibration date and Stockfish version of the current UCI_Elo fit were not confirmed. The commit page showed no date.

## Key Question 5: Existing open engine-annotated datasets that could replace local labelling

### Takeaway
Two large, permissively licensed datasets exist and could replace most local labelling. The Lichess evaluations DB has about 419M positions with Stockfish evals and PVs, under CC0. DeepMind's ChessBench has 10M games and about 15B Stockfish 16 action-value annotations; its code is Apache-2.0 and its data CC-BY 4.0, with the Lichess-derived parts CC0. Lc0 training data is ODbL/DbCL.

### Cited Findings
- Lichess evaluations DB: "418,731,891 chess positions evaluated with Stockfish", produced in users' browsers on the analysis board with "various flavours of Stockfish" (version not specified). Format is `lichess_db_eval.jsonl.zst`, one JSON per line, with `fen` and `evals[]`. Each eval has `knodes`, `depth`, and `pvs[]`, and each PV has `cp` or `mate` plus `line` in UCI. Exports are under CC0. Page last updated 2026-12-02 — [database.lichess.org](https://database.lichess.org/)
- Lichess puzzles DB: "6,217,718 chess puzzles, rated, and tagged", as CSV (PuzzleId, FEN, Moves, Rating, RatingDeviation, Popularity, NbPlays, Themes, GameUrl, OpeningTags, DailyDate), under CC0 — [database.lichess.org](https://database.lichess.org/)
- DeepMind ChessBench (searchless_chess): "10 million chess games with legal move and value annotations (15 billion data points)", annotated by "Stockfish 16". Code is under Apache 2.0. The dataset is CC-BY 4.0, except for portions that are CC0 from lichess.org. The train action-value split totals about 1.1 TB (2,148 shards), behavioural cloning 34 GB, state-value 36 GB, and the puzzles file 4.5 MB — [google-deepmind/searchless_chess](https://github.com/google-deepmind/searchless_chess)
- Lc0 training data: ODbL (collection) and DbCL (contents) — [lczero.org blog](https://draft.lczero.org/blog/2021/06/the-importance-of-open-data)

### Inferences
- For a laptop project, the Lichess eval DB (CC0, no attribution required) is the simplest drop-in. It already contains multi-PV Stockfish lines with depth and knodes, so you can filter for depth ≥ N. Caveats: mixed Stockfish versions and depths, and positions biased toward those people analysed.
- ChessBench's state-value split (36 GB) is a manageable download with uniform Stockfish 16 labels. The full action-value split (1.1 TB) is probably too large for a laptop. CC-BY requires attribution.
- Local Stockfish labelling is then mainly needed for positions specific to the app (for example the user's own games), or to add WDL values, which neither dataset stores directly. WDL can be computed from cp with Stockfish's WDL model formula, but the model coefficients differ between versions.

### Gaps
- ChessBench's per-position Stockfish time or depth limit was not stated on the README page fetched (described in the paper; not verified here).
- No official "Stockfish training data" licence page was checked. Stockfish's NNUE training data is partly Lc0's ODbL data, per the Stockfish README.
- The exact download size of the Lichess eval file was not captured.
