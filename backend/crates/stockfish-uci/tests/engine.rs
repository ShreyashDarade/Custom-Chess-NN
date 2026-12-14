//! Runs against the real Stockfish binary when present (skipped otherwise).

use std::path::PathBuf;
use std::time::Duration;

use stockfish_uci::{AnalyseOptions, StockfishPool, Terminal, detect_path};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

async fn pool(size: usize) -> Option<StockfishPool> {
    let path = detect_path(Some(&repo_root()))?;
    let pool = StockfishPool::start(Some(path), size).await;
    pool.is_available().then_some(pool)
}

#[tokio::test]
async fn analyses_positions_with_multipv() {
    let Some(pool) = pool(2).await else {
        eprintln!("stockfish not found; skipping");
        return;
    };
    let a = pool
        .analyse(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            AnalyseOptions { depth: 10, multipv: 3, timeout: Duration::from_secs(20) },
        )
        .await
        .unwrap();
    assert_eq!(a.lines.len(), 3);
    assert!(a.depth >= 10);
    assert!(a.best_move.is_some());
    assert_eq!(a.lines[0].pv_uci.len(), a.lines[0].pv_san.len());
    let cp = a.white_cp().unwrap();
    assert!(cp.abs() < 150, "start position eval {cp}");

    // black to move, white is a queen up: score must be positive from White's POV
    let b = pool
        .analyse(
            "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
            AnalyseOptions { depth: 8, multipv: 1, timeout: Duration::from_secs(20) },
        )
        .await
        .unwrap();
    assert!(b.white_cp().unwrap() > 300, "{:?}", b.lines);

    // mate in one for white
    let m = pool
        .analyse(
            "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
            AnalyseOptions { depth: 6, multipv: 1, timeout: Duration::from_secs(20) },
        )
        .await
        .unwrap();
    assert_eq!(m.best_move.as_deref(), Some("d1d8"));
    assert_eq!(m.best_move_san.as_deref(), Some("Rd8#"));
    assert_eq!(m.lines[0].mate, Some(1));

    // checkmated position does not need the engine
    let t = pool
        .analyse(
            "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
            AnalyseOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(t.terminal, Some(Terminal::Checkmate));
    assert_eq!(t.white_cp(), Some(-10_000));
}

#[tokio::test]
async fn concurrent_requests_share_the_pool() {
    let Some(pool) = pool(2).await else {
        eprintln!("stockfish not found; skipping");
        return;
    };
    let fens = [
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    ];
    let mut handles = Vec::new();
    for f in fens {
        let p = pool.clone();
        handles.push(tokio::spawn(async move {
            p.analyse(f, AnalyseOptions { depth: 8, multipv: 2, timeout: Duration::from_secs(20) })
                .await
        }));
    }
    for h in handles {
        let a = h.await.unwrap().unwrap();
        assert!(a.best_move.is_some());
    }
    assert!(pool.analyse("garbage", AnalyseOptions::default()).await.is_err());
}

#[tokio::test]
async fn deadline_returns_partial_result() {
    let Some(pool) = pool(1).await else {
        eprintln!("stockfish not found; skipping");
        return;
    };
    let a = pool
        .analyse(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            AnalyseOptions { depth: 60, multipv: 1, timeout: Duration::from_millis(300) },
        )
        .await
        .unwrap();
    assert!(a.best_move.is_some());
    assert!(a.depth < 60);
}
