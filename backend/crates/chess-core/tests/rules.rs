use chess_core::game::{parse_uci_move, uci_line_to_san};
use chess_core::pgn::{PgnMove, parse_pgn, write_pgn};
use chess_core::shakmaty::{CastlingMode, Chess, fen::Fen, perft};
use chess_core::{Color, Game, GameResult, OpeningTree, START_FEN, Termination};

fn pos(fen: &str) -> Chess {
    fen.parse::<Fen>()
        .unwrap()
        .into_position(CastlingMode::Standard)
        .unwrap()
}

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}

// ---------------------------------------------------------------- perft

#[test]
fn perft_start_position() {
    let p = pos(START_FEN);
    assert_eq!(perft(&p, 1), 20);
    assert_eq!(perft(&p, 2), 400);
    assert_eq!(perft(&p, 3), 8_902);
    assert_eq!(perft(&p, 4), 197_281);
}

#[test]
fn perft_kiwipete() {
    let p = pos("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    assert_eq!(perft(&p, 1), 48);
    assert_eq!(perft(&p, 2), 2_039);
    assert_eq!(perft(&p, 3), 97_862);
}

#[test]
fn perft_position_3_endgame() {
    let p = pos("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1");
    assert_eq!(perft(&p, 1), 14);
    assert_eq!(perft(&p, 2), 191);
    assert_eq!(perft(&p, 3), 2_812);
    assert_eq!(perft(&p, 4), 43_238);
}

#[test]
fn perft_position_4_promotions() {
    let p = pos("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1");
    assert_eq!(perft(&p, 1), 6);
    assert_eq!(perft(&p, 2), 264);
    assert_eq!(perft(&p, 3), 9_467);
}

#[test]
fn perft_position_5() {
    let p = pos("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8");
    assert_eq!(perft(&p, 1), 44);
    assert_eq!(perft(&p, 2), 1_486);
    assert_eq!(perft(&p, 3), 62_379);
}

// ---------------------------------------------------------------- rules

#[test]
fn checkmate_fools_mate() {
    let g = Game::from_uci_moves(START_FEN, &s(&["f2f3", "e7e5", "g2g4", "d8h4"])).unwrap();
    let o = g.outcome().unwrap();
    assert_eq!(o.result, GameResult::BlackWins);
    assert_eq!(o.termination, Termination::Checkmate);
    assert_eq!(g.moves().last().unwrap().san, "Qh4#");
    assert!(g.legal_moves_uci().is_empty());
}

#[test]
fn stalemate_detected() {
    let mut g = Game::from_fen("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1").unwrap();
    // Qf7 is already there; Kg6 with Qf7 vs Kh8: black to move would be stalemate after a waiting move.
    g.play_uci("g6h6").unwrap();
    let o = g.outcome().unwrap();
    assert_eq!(o.termination, Termination::Stalemate);
    assert_eq!(o.result, GameResult::Draw);
}

#[test]
fn threefold_repetition() {
    let mut g = Game::new();
    for u in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"] {
        g.play_uci(u).unwrap();
        assert!(!g.is_over(), "ended early at {u}");
    }
    g.play_uci("f6g8").unwrap();
    assert_eq!(g.repetition_count(), 3);
    let o = g.outcome().unwrap();
    assert_eq!(o.termination, Termination::ThreefoldRepetition);
    assert_eq!(o.result, GameResult::Draw);
}

#[test]
fn fifty_move_rule() {
    let mut g = Game::from_fen("8/8/4k3/8/8/4K3/8/R7 w - - 98 80").unwrap();
    g.play_uci("a1a2").unwrap();
    assert!(!g.is_over());
    g.play_uci("e6d6").unwrap();
    let o = g.outcome().unwrap();
    assert_eq!(o.termination, Termination::FiftyMoveRule);
}

#[test]
fn insufficient_material() {
    let mut g = Game::from_fen("8/8/4k3/8/3n4/4K3/8/8 w - - 0 1").unwrap();
    // K+N vs K is already insufficient
    assert_eq!(
        g.outcome().unwrap().termination,
        Termination::InsufficientMaterial
    );
    let mut g2 = Game::from_fen("8/8/4k3/8/3r4/4K3/8/8 w - - 0 1").unwrap();
    assert!(!g2.is_over());
    g2.play_uci("e3d4").unwrap(); // captures the rook
    assert_eq!(
        g2.outcome().unwrap().termination,
        Termination::InsufficientMaterial
    );
    assert!(g.play_uci("e3e4").is_err());
}

#[test]
fn max_plies_adjudication() {
    let mut g = Game::new().with_max_plies(Some(4));
    for u in ["e2e4", "e7e5", "g1f3"] {
        g.play_uci(u).unwrap();
    }
    assert!(!g.is_over());
    g.play_uci("b8c6").unwrap();
    assert_eq!(g.outcome().unwrap().termination, Termination::MaxPlies);
}

#[test]
fn promotion_and_underpromotion() {
    let base = "8/P6k/8/8/8/8/6K1/8 w - - 0 1";
    for (u, san) in [("a7a8q", "a8=Q"), ("a7a8n", "a8=N"), ("a7a8r", "a8=R"), ("a7a8b", "a8=B")] {
        let mut g = Game::from_fen(base).unwrap();
        let m = g.play_uci(u).unwrap();
        assert!(m.san.starts_with(san), "{u} -> {}", m.san);
        assert_eq!(m.uci, u);
    }
    // missing promotion piece is illegal
    let mut g = Game::from_fen(base).unwrap();
    assert!(g.play_uci("a7a8").is_err());
    // capture-promotion with check
    let mut g = Game::from_fen("1r5k/P7/8/8/8/8/6K1/8 w - - 0 1").unwrap();
    let m = g.play_uci("a7b8q").unwrap();
    assert_eq!(m.san, "axb8=Q+");
}

#[test]
fn en_passant() {
    let mut g = Game::new();
    for u in ["e2e4", "a7a6", "e4e5", "d7d5"] {
        g.play_uci(u).unwrap();
    }
    assert!(g.fen().contains(" d6 "), "{}", g.fen());
    let m = g.play_uci("e5d6").unwrap();
    assert_eq!(m.san, "exd6");
    assert!(g.fen().starts_with("rnbqkbnr/1pp1pppp/p2P4/8/8/8/"), "{}", g.fen());
    // en passant no longer available one move later
    let mut g = Game::new();
    for u in ["e2e4", "a7a6", "e4e5", "d7d5", "g1f3", "h7h6"] {
        g.play_uci(u).unwrap();
    }
    assert!(g.play_uci("e5d6").is_err());
}

#[test]
fn castling_rules() {
    let mut g = Game::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
    let m = g.play_uci("e1g1").unwrap();
    assert_eq!(m.san, "O-O");
    let m = g.play_uci("e8c8").unwrap();
    assert_eq!(m.san, "O-O-O");
    // castling through check is illegal
    let mut g = Game::from_fen("r3k2r/8/8/8/8/8/5r2/R3K2R w KQkq - 0 1").unwrap();
    assert!(g.play_uci("e1g1").is_err());
    // after the king moved, castling rights are gone
    let mut g = Game::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
    for u in ["e1f1", "e8f8", "f1e1", "f8e8"] {
        g.play_uci(u).unwrap();
    }
    assert!(g.play_uci("e1g1").is_err());
    assert!(g.fen().contains(" w - "), "{}", g.fen());
}

#[test]
fn rejects_bad_input() {
    let mut g = Game::new();
    assert!(g.play_uci("e2e5").is_err());
    assert!(g.play_uci("zz").is_err());
    assert!(g.play_uci("").is_err());
    assert!(Game::from_fen("not a fen").is_err());
    assert!(Game::from_fen("8/8/8/8/8/8/8/8 w - - 0 1").is_err()); // no kings
    assert!(parse_uci_move(g.position(), "e7e5").is_err()); // wrong side
}

#[test]
fn san_line_conversion() {
    assert_eq!(
        uci_line_to_san(START_FEN, &s(&["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"])),
        s(&["e4", "e5", "Nf3", "Nc6", "Bb5"])
    );
}

// ---------------------------------------------------------------- PGN

#[test]
fn pgn_round_trip() {
    let ucis = s(&[
        "e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "f3g5", "d7d5", "e4d5", "f6d5", "g5f7",
        "e8f7", "d1f3", "f7e6", "b1c3", "c6b4", "e1g1",
    ]);
    let g = Game::from_uci_moves(START_FEN, &ucis).unwrap();
    let moves: Vec<PgnMove> = g
        .moves()
        .iter()
        .enumerate()
        .map(|(i, m)| PgnMove {
            san: m.san.clone(),
            clock_ms: Some(300_000 - i as i64 * 1_000),
        })
        .collect();
    let tags = vec![
        ("Event".to_string(), "Test \"quoted\"".to_string()),
        ("White".to_string(), "Alice".to_string()),
        ("Black".to_string(), "Bob".to_string()),
        ("TimeControl".to_string(), "300+0".to_string()),
    ];
    let text = write_pgn(&tags, START_FEN, &moves, GameResult::Ongoing);
    assert!(text.contains("[%clk 0:05:00]"));
    let parsed = parse_pgn(&text);
    assert_eq!(parsed.len(), 1);
    let p = &parsed[0];
    assert!(p.error.is_none(), "{:?}", p.error);
    assert_eq!(p.tag("White"), Some("Alice"));
    assert_eq!(p.tag("Event"), Some("Test \"quoted\""));
    let parsed_ucis: Vec<String> = p.moves.iter().map(|m| m.uci.clone()).collect();
    assert_eq!(parsed_ucis, ucis);
    assert_eq!(p.moves[1].clock_ms, Some(299_000));
    assert_eq!(p.result, GameResult::Ongoing);
}

#[test]
fn pgn_from_fen_round_trip() {
    let fen = "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 3 20";
    let mut g = Game::from_fen(fen).unwrap();
    g.play_uci("e8c8").unwrap();
    g.play_uci("e1g1").unwrap();
    let moves: Vec<PgnMove> = g
        .moves()
        .iter()
        .map(|m| PgnMove {
            san: m.san.clone(),
            clock_ms: None,
        })
        .collect();
    let text = write_pgn(&[], fen, &moves, GameResult::Draw);
    assert!(text.contains("20... O-O-O 21. O-O 1/2-1/2"), "{text}");
    let p = &parse_pgn(&text)[0];
    assert_eq!(p.start_fen, fen);
    assert_eq!(p.moves.len(), 2);
    assert_eq!(p.result, GameResult::Draw);
}

#[test]
fn pgn_import_multiple_games_with_noise() {
    let text = r#"
[Event "Rated Blitz game"]
[Site "https://lichess.org/abc"]
[White "A"]
[Black "B"]
[Result "1-0"]

1. e4 { [%eval 0.2] [%clk 0:03:00] } 1... e5 $1 2. Nf3!? (2. Nc3 Nf6 (2... Nc6) 3. f4) 2... Nc6
; a line comment
3. Bb5 a6?! 4. Ba4 Nf6 5. 0-0 1-0

[Event "Second"]
[White "C"]
[Black "D"]
[Result "0-1"]

1. f3 e5 2. g4 Qh4# 0-1
[Event "Third, illegal"]
[Result "*"]

1. e4 e5 2. Ke3 Nf6 *
"#;
    let games = parse_pgn(text);
    assert_eq!(games.len(), 3);
    let g1 = &games[0];
    assert!(g1.error.is_none());
    assert_eq!(g1.moves.len(), 9);
    assert_eq!(g1.moves[0].clock_ms, Some(180_000));
    assert_eq!(g1.moves[8].san, "O-O");
    assert_eq!(g1.result, GameResult::WhiteWins);
    let g2 = &games[1];
    assert_eq!(g2.result, GameResult::BlackWins);
    let game2 = g2.to_game().unwrap();
    assert_eq!(game2.outcome().unwrap().termination, Termination::Checkmate);
    let g3 = &games[2];
    assert_eq!(g3.moves.len(), 2);
    assert!(g3.error.is_some());
}

// ---------------------------------------------------------------- opening tree

#[test]
fn opening_tree_lookup() {
    let json = r#"{
      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -": {"eco":"A00","opening":"Start","total_games":10,
         "moves":[{"uci":"e2e4","san":"e4","games":6,"white_win_rate":0.5,"draw_rate":0.1,"black_win_rate":0.4,"avg_elo":1500}]},
      "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -": {"eco":"B00","opening":"King's Pawn","total_games":6,"moves":[]},
      "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -": {"eco":"B20","opening":"Sicilian Defense","total_games":3,"moves":[]}
    }"#;
    let tree = OpeningTree::from_json(json).unwrap();
    let (fen, node) = tree.explore(START_FEN).unwrap();
    assert_eq!(fen, START_FEN);
    assert_eq!(node.unwrap().moves[0].uci, "e2e4");
    assert!(tree.is_book_move(START_FEN, "e2e4", 1));
    // e3 en-passant square in the FEN is not part of the key
    let after_e4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1";
    assert_eq!(tree.get(after_e4).unwrap().eco, "B00");
    let info = tree.classify(START_FEN, &s(&["e2e4", "c7c5", "g1f3"])).unwrap();
    assert_eq!(info.eco, "B20");
    assert_eq!(info.name, "Sicilian Defense");
    assert!(tree.classify(START_FEN, &s(&["d2d4"])).is_none());
}

#[test]
fn colors_parse() {
    assert_eq!(chess_core::parse_color("White"), Some(Color::White));
    assert_eq!(chess_core::color_name(Color::Black), "black");
}
