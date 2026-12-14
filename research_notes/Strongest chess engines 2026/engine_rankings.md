# Strongest chess engines as of late 2026: rating lists and competitions

Research date: 2026-12-13. All numbers were fetched from the cited pages on that date unless noted. Expected-score figures use the standard logistic Elo formula E = 1 / (1 + 10^(-d/400)) and were calculated by the researcher. They are not taken from any source.

## Q1. Current top ~10 engines on CCRL (40/15, Blitz, 40/2 FRC) and CEGT

### Takeaway
Stockfish is #1 on all three CCRL lists fetched (Dec 2026 snapshots). Its lead on 40/15 is tiny and inside the error bars: 2 Elo over Triumviratus 8.0 and 5 over Reckless 0.9.0. On Blitz the lead is larger (+18 Elo over #2), and on 40/2 FRC it is +6 Elo. The chasing pack is now Triumviratus, Reckless, PlentyChess, Gaia, pawnocchio, Torch and Obsidian. Lc0 appears only on the FRC list (#7) among the top 10s fetched. CEGT could not be fetched.

### Cited Findings

**CCRL 40/15 (all engines, best versions only), snapshot dated 11 Dec 2026** — [CCRL 40/15](https://computerchess.org.uk/ccrl/4040/)

| # | Engine (exact version as listed) | Elo | ± | Games |
|---|---|---|---|---|
| 1 | Stockfish 18 64-bit 4CPU | 3648 | 12 | 1466 |
| 2 | Triumviratus 8.0 64-bit 4CPU | 3646 | 16 | 716 |
| 3 | Reckless 0.9.0 64-bit 4CPU | 3643 | 12 | 1708 |
| 4 | PlentyChess 7.0.0 64-bit 4CPU | 3641 | 11 | 2029 |
| 5 | pawnocchio 2.0.1 64-bit 4CPU | 3641 | 13 | 1306 |
| 6 | Gaia 4.4.3 64-bit 4CPU | 3640 | 16 | 718 |
| 7 | Torch v4d 64-bit 4CPU | 3639 | 12 | 1541 |
| 8 | Coda 0.9.4 64-bit 4CPU | 3637 | 16 | 720 |
| 9 | Integral v8 64-bit 4CPU | 3637 | 16 | 750 |
| 10 | Cinder 0.6.1 64-bit 4CPU | 3636 | 14 | 990 |
| 11 | Hobbes 4.0 64-bit 4CPU | 3636 | 18 | 584 |
| 12 | Obsidian 16.0 64-bit 4CPU | 3635 | 10 | 2371 |
| 13 | Alexandria 9.0.0 64-bit 4CPU | 3634 | 12 | 1659 |
| 14 | Stormphrax 8.0.0 64-bit 4CPU | 3634 | 13 | 1211 |
| 15–16 | Caissa 2.0 / Viridithas 20.0.0 64-bit 4CPU | 3631 | 17 / 14 | 628 / 1122 |

- The top 16 engines on 40/15 sit within 17 Elo of each other (3648 to 3631), and most error bars are ±10–18 — [CCRL 40/15](https://computerchess.org.uk/ccrl/4040/)
- The top Stockfish entry on 40/15 is Stockfish 18, not Stockfish 19. Stockfish 19 did not appear in the top-15 extract of the 11 Dec 2026 snapshot — [CCRL 40/15](https://computerchess.org.uk/ccrl/4040/). Only the first ~100k characters of the page were parsed, so a lower-ranked or provisional SF19 entry cannot be ruled out.

**CCRL Blitz (2'+1"), all engines, best versions only, snapshot dated 12 Dec 2026** — [CCRL Blitz](https://computerchess.org.uk/ccrl/404/)

| # | Engine (exact version as listed) | Elo | ± | Games |
|---|---|---|---|---|
| 1 | Stockfish 19 64-bit 8CPU | 3805 | 21 | 629 |
| 2 | Triumviratus 8.0 64-bit | 3787 | 12 | 1722 |
| 3 | Gaia 4.4.3 64-bit | 3781 | 22 | 423 |
| 4 | Torch v4 64-bit 8CPU | 3780 | 14 | 1210 |
| 5 | Obsidian 16.0 64-bit 8CPU | 3775 | 12 | 1949 |
| 6 | PlentyChess 8.0.0 64-bit | 3773 | 10 | 3142 |
| 7–8 | Coda 0.9.4 64-bit | 3769 | 11 | 2306 |
| 7–8 | Reckless 0.9.0 64-bit | 3769 | 9 | 4251 |
| 9 | Cinder 0.6.1 64-bit | 3762 | 11 | 2678 |
| 10 | Berserk 20250606 64-bit 8CPU | 3761 | 14 | 1208 |
| 11–13 | Dragon by Komodo 3.3 64-bit 8CPU | 3758 | 9 | 4225 |
| 11–13 | Hobbes 4.0 64-bit | 3758 | 13 | 1614 |
| 11–13 | pawnocchio 2.0 64-bit | 3758 | 10 | 3604 |
| 14 | Alexandria 8.0.0 64-bit 8CPU | 3756 | 10 | 3078 |
| 15 | Integral 8 64-bit | 3754 | 10 | 3184 |

- On this "best versions" list, Stockfish 19, Torch, Obsidian, Berserk, Dragon and Alexandria are shown in 8CPU configurations, while Triumviratus, Gaia, PlentyChess, Reckless and others are shown without a CPU tag (presumably single-thread) — [CCRL Blitz](https://computerchess.org.uk/ccrl/404/)

**CCRL 40/2 FRC (Fischer Random), all engines, best versions only, snapshot dated 5 Dec 2026** — [CCRL 40/2 FRC](https://computerchess.org.uk/ccrl/404FRC/)

| # | Engine | Elo | ± | Games |
|---|---|---|---|---|
| 1 | Stockfish 19 | 4114 | 8 | 6632 |
| 2 | Triumviratus 8.1 | 4108 | 10 | 3048 |
| 3 | Reckless 0.9.0 | 4101 | 7 | 8518 |
| 4 | Gaia 4.4.3 | 4096 | 9 | 3649 |
| 5 | Torch v4 | 4082 | 7 | 10400 |
| 6 | pawnocchio 2.0.1 | 4081 | 9 | 4689 |
| 7 | Lc0 0.32.1 RTX 5050 BT4-it332 | 4079 | 16 | 863 |
| 8 | PlentyChess 8.0.0 | 4077 | 9 | 3910 |
| 9–10 | Hobbes 4.0 | 4073 | 10 | 3600 |
| 9–10 | Stormphrax 8.0.0 | 4073 | 8 | 4962 |

**Stockfish release context**
- Stockfish 18 was released 31 Jan 2026 and claims "up to 46" Elo over Stockfish 17, winning four times as many game pairs as it loses — [Stockfish blog: SF18](https://stockfishchess.org/blog/2026/stockfish-18/). The GitHub release text reportedly frames it as up to +46 vs SF16 and up to +20 vs SF17.1, per a search summary of [GitHub releases](https://github.com/official-stockfish/Stockfish/releases). This conflicts with the blog and was not verified directly.
- Stockfish 19 was released 5 Sep 2026 and claims "up to 44" Elo over Stockfish 18, winning "more than three times as many game pairs as it loses". It gives no time controls on the page — [Stockfish blog: SF19](https://stockfishchess.org/blog/2026/stockfish-19/)

**CEGT**
- cegt.net could not be fetched (TLS error on both the http and https versions of the 40/4 list URL on 2026-12-13) — [CEGT 40/4](https://www.cegt.net/40_4_Ratinglist/40_4_single/rangliste.html)

### Inferences
- Stockfish is still #1 on every CCRL list, but under CCRL 40/15 conditions (4 CPU, ~15-minute games) the top engines have converged. The SF18 lead over #2 and #3 is smaller than the ±12–16 error bars, so it is not statistically meaningful on that list alone.
- The 40/15 list may not yet show SF19's improvement. If SF19 really is ~+44 over SF18 in self-play, Stockfish's true lead at longer time controls is probably larger than 2 Elo once SF19 is tested. Self-play gains usually shrink against other engines, so this is a hypothesis, not a measured result.
- The +18 Blitz lead is confounded by hardware. SF19 is the 8CPU build, while #2 Triumviratus is apparently single-thread.
- Lc0 (GPU, neural MCTS) is mostly absent from CCRL top-10s, which are CPU-oriented. Its standing is better judged from TCEC and CCC.
- "Newcomer" engines such as Triumviratus, Reckless, Gaia, pawnocchio, Coda, Cinder and Hobbes now rate at or above older top engines (Berserk, Dragon 3.3, Caissa, Alexandria) on CCRL.

### Gaps
- CEGT list data (versions, Elo, date) could not be retrieved, so no CEGT numbers are given.
- Whether SF19 has a (provisional) entry on CCRL 40/15 was not confirmed, because only part of the page was parsed.
- Leela Chess Zero's rating on CCRL 40/15 and Blitz was not found in the top-15 extracts.

## Q2. Recent TCEC Superfinals and Chess.com CCC results (2025–2026)

### Takeaway
Stockfish won every TCEC Superfinal in 2025–2026. S27 ended Jan 2025 and S28 ran Jun–Sep 2025, both against Lc0. S29 ran Jan–Apr 2026 against Reckless, the first non-Lc0 finalist in years. It also won TCEC FRD 5 and Swiss 10 in 2026 and every CCC title from CCC 22 through CCC 25 Bullet (2024–2026). The runners-up were Torch or Lc0, and Torch took most of the recent ones.

### Cited Findings

**TCEC main seasons (Superfinal results, W/D/L from Stockfish's side)** — [Wikipedia: TCEC](https://en.wikipedia.org/wiki/Top_Chess_Engine_Championship) (page last edited 23 Nov 2026)

| Season | Dates | Winner (version) | Runner-up (version) | W/D/L | Score |
|---|---|---|---|---|---|
| 26 (older, 2024) | May–Jun 2024 | Stockfish dev-20240513 | LCZero 0.31-dag-5350a2e-BT4 | +31 =52 −17 | 57–43 |
| 27 | Oct 2024–Jan 2025 | Stockfish dev-20241208 | LCZero 0.31-dag-f7fb268-BT4 | +35 =47 −18 | 58.5–41.5 |
| 28 | Jun–Sep 2025 | Stockfish dev-20250824 (18th title) | LCZero 0.33-dev-b4e98c1-BT4 | +36 =43 −21 | 57.5–42.5 |
| 29 | Jan–Apr 2026 | Stockfish dev-20260318 (19th title) | Reckless 0.10.0-dev-b5462f11 | +41 =36 −23 | 59–41 |

(Score column computed from W/D/L.)

- S28: Stockfish scored 57.5/100 vs Leela Chess Zero (Aug–Sep 2025). This matches the W/D/L above — [Chessdom S28 report](https://www.chessdom.com/stockfish-dominates-tcec-superfinal-wins-the-title-for-the-18th-time/), via search snippet. The page returned HTTP 429 when fetched.
- S29: Stockfish beat Reckless 59–41 in a 100-game Superfinal. It was Stockfish's 19th TCEC title and its 12th consecutive season title — [Chessdom S29 report](https://www.chessdom.com/stockfish-claims-its-19th-tcec-title-defeating-reckless-in-the-superfinal/), via search snippet. A direct fetch returned HTTP 429.
- A Chessdom headline, "Reckless breaks a duopoly in a historic computer chess shake-up", refers to Reckless displacing Lc0 as Stockfish's challenger — [Chessdom](https://www.chessdom.com/reckless-breaks-a-duopoly-in-a-historic-computer-chess-shake-up/). The article body could not be fetched (HTTP 429), so the exact event and standings are unverified.
- Other 2026 TCEC events: TCEC Cup 16 (Jan 2026); TCEC FRD 5 (Apr–May 2026), won by Stockfish dev-20260525; TCEC Swiss 10 (Oct–Nov 2026), won by Stockfish dev-20260930 — [Wikipedia: TCEC](https://en.wikipedia.org/wiki/Top_Chess_Engine_Championship)
- No Season 30 Superfinal result was found as of 2026-12-13. Wikipedia lists S29 as the latest completed league season — [Wikipedia: TCEC](https://en.wikipedia.org/wiki/Top_Chess_Engine_Championship)

**Chess.com Computer Chess Championship (CCC)** — [Wikipedia: CCC](https://en.wikipedia.org/wiki/Chess.com_Computer_Chess_Championship) (years only, no scores)

| Event | Year | Winner | Runner-up |
|---|---|---|---|
| CCC 24 Blitz (3+2) | 2024 | Stockfish (36th title) | Torch |
| CCC 24 Rapid (10+3) | 2025 | Stockfish (37th) | Leela Chess Zero |
| CCC 24 Bullet (1+1) | 2025 | Stockfish (38th) | Torch |
| CCC 25 Blitz (3+2) | 2025 | Stockfish (39th) | Torch |
| CCC 25 Rapid (10+3) | 2025 | Stockfish (40th) | Torch |
| CCC 25 Bullet (1+1) | 2026 | Stockfish (41st) | Torch |

- CCC 22 and CCC 23 (all 2024, older) were also all won by Stockfish. The runners-up were Torch in Blitz and Bullet and Lc0 in Rapid — [Wikipedia: CCC](https://en.wikipedia.org/wiki/Chess.com_Computer_Chess_Championship)
- Lc0 last won a CCC main final in CCC 13, beating Stockfish 106–94. That was an older event, years before 2024 — [Chess.com news](https://www.chess.com/news/view/13th-computer-chess-championship-leela-chess-zero-stockfish)
- A TalkChess thread (14–15 Sep 2025) reports a 100-game no-book blitz match that LCZero won 50.5–49.5 over Stockfish (+1 =99 −0). The event and versions are not stated, and it may not be an official CCC match — [TalkChess](https://talkchess.com/viewtopic.php?p=982945). Low reliability as evidence.

### Inferences
- From 2025 to 2026 the challenger changed. Lc0 was the TCEC finalist through S28 (2025). Reckless, a CPU/NNUE engine, reached the S29 Superfinal (2026). In CCC, Torch (from the Chess.com team) has replaced Lc0 as the usual runner-up.
- Stockfish's TCEC title streak continues through 2026. The researcher found no TCEC or CCC main-event loss by Stockfish in 2025–2026 in the sources checked.

### Gaps
- No W/D/L or final scores for CCC 24/25 events could be obtained. The Wikipedia table gives years only, and no Chess.com articles for those events were found.
- It is unclear whether a CCC 26 has started or finished in 2026.
- The Chessdom articles (S29 details, the "duopoly" article) were rate-limited (HTTP 429), so their details, such as hardware and the S29 division standings, are unverified beyond search snippets.
- Exact game dates for the S28/S29 Superfinals are not available beyond the month ranges.

## Q3. Gap between #1 (Stockfish) and #2/#3, in Elo and expected score

### Takeaway
On CCRL the gap is small: 2–5 Elo on 40/15, which is statistically a tie, 18–25 Elo on Blitz, and 6–13 Elo on FRC. In expected score per game that is about 50.3–54%. In head-to-head TCEC Superfinals Stockfish has scored 57.5–59%, which implies roughly 50–65 Elo. That figure is inflated by TCEC's unbalanced opening book and is not directly comparable to the list Elo.

### Cited Findings (ratings from the sources above, expected scores calculated)

| Comparison | Elo diff | Expected score for Stockfish |
|---|---|---|
| CCRL 40/15: SF18 (3648) vs Triumviratus 8.0 (3646) | +2 | ~50.3% |
| CCRL 40/15: SF18 vs Reckless 0.9.0 (3643) | +5 | ~50.7% |
| CCRL 40/15: SF18 vs Torch v4d (3639) | +9 | ~51.3% |
| CCRL 40/15: SF18 vs Obsidian 16.0 (3635) | +13 | ~51.9% |
| CCRL Blitz: SF19 8CPU (3805) vs Triumviratus 8.0 (3787) | +18 | ~52.6% |
| CCRL Blitz: SF19 vs Torch v4 8CPU (3780) | +25 | ~53.6% |
| CCRL Blitz: SF19 vs Obsidian 16.0 8CPU (3775) | +30 | ~54.3% |
| CCRL Blitz: SF19 vs Berserk 20250606 8CPU (3761) | +44 | ~56.3% |
| CCRL Blitz: SF19 vs Dragon by Komodo 3.3 8CPU (3758) | +47 | ~56.7% |
| CCRL FRC: SF19 (4114) vs Triumviratus 8.1 (4108) | +6 | ~50.9% |
| CCRL FRC: SF19 vs Reckless 0.9.0 (4101) | +13 | ~51.9% |
| CCRL FRC: SF19 vs Lc0 0.32.1 BT4 (4079) | +35 | ~55.0% |

Sources: [CCRL 40/15](https://computerchess.org.uk/ccrl/4040/), [CCRL Blitz](https://computerchess.org.uk/ccrl/404/), [CCRL 40/2 FRC](https://computerchess.org.uk/ccrl/404FRC/)

TCEC Superfinal match scores, converted to an implied Elo gap (researcher's calculation from the W/D/L on [Wikipedia: TCEC](https://en.wikipedia.org/wiki/Top_Chess_Engine_Championship)):
- S27, vs Lc0 (ended Jan 2025): 58.5% → ~+60 Elo
- S28, vs Lc0 (Sep 2025): 57.5% → ~+52 Elo
- S29, vs Reckless (Apr 2026): 59% → ~+63 Elo

### Inferences
- The best estimate is that Stockfish is the strongest engine as of Dec 2026, but by a slim margin on rating lists. At CCRL 40/15 conditions the lead is a few Elo and within the error bars. On Blitz and FRC it is roughly 6–25 Elo over the next best engine.
- Stockfish's lead looks larger in TCEC head-to-heads (~+50–65 Elo implied). Two things probably explain this. TCEC uses imbalanced openings that turn small strength differences into decisive results. TCEC also runs on much stronger hardware at long time controls. So the match percentage is not the same as a balanced-position Elo gap.
- Engines formerly considered #2–#3 (Lc0, Torch, Berserk, Dragon/Komodo, Caissa) have been joined or passed on CCRL by Triumviratus, Reckless, Gaia, PlentyChess and pawnocchio. On CCRL Blitz, Dragon 3.3 and Berserk trail Stockfish 19 by ~45 Elo.
- The Blitz gap is partly a hardware artifact (8CPU Stockfish vs a single-thread #2), so it should be cited with that caveat.

### Gaps
- There is no single "same hardware, balanced openings" head-to-head between SF19 and Reckless, Triumviratus or Torch from an independent tester in the sources found.
- CEGT gaps are unavailable.

## Q4. Top engines vs top humans

### Takeaway
No rigorous, well-sourced 2025–2026 measurement of the engine-human Elo gap was found. Engine-list Elo (e.g. CCRL ~3650–3800) is measured only in engine-vs-engine pools and is not on the FIDE scale, so direct subtraction from human ratings (Carlsen ~2830–2880) is unreliable.

### Cited Findings
- A 2016 ICGA Journal paper noted that whether an engine rating computed only from games against other programs is comparable to human ratings "is not easy to answer". This is older than 2025 — [ICGA Journal 2016](https://journals.sagepub.com/doi/full/10.3233/ICG-160012)
- A 2020 study estimated a depth-limited Stockfish 8 at ~3150 and unconstrained Stockfish 8 at ~3300, against Carlsen's FIDE 2872 (Jan 2020). This is older than 2025 — [arXiv 2005.12638](https://arxiv.org/pdf/2005.12638)
- A LessWrong post (19 Sep 2024, older than 2025) quotes Stockfish 17 at "3640, possibly an underestimate". It gives no sourcing or calibration method and should be treated as non-authoritative — [LessWrong](https://lesswrong.com/posts/qxfAXFq6799i2Cdef/just-how-good-are-modern-chess-computers)

### Inferences
- The only safe statement is qualitative. Top engines are far stronger than any human, and no top human has won a classical even match against a top engine in many years. A precise Elo gap such as "~800 points" comes from mixing engine-pool and FIDE scales and should not be stated as fact.

### Gaps
- No 2025–2026 study, odds-match series or official statement quantifying the human-engine gap was found.
- No sourced recent human vs top-engine match results were found.
