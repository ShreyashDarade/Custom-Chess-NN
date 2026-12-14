//! Arena stress and behaviour tests with random movers (no ML service needed).

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arena::{
    ArenaEvent, MovePicker, MoveRequest, Participant, PickError, PickedMove, RandomMover,
    RunStatus, TournamentConfig, TournamentRunner, compute_standings,
};
use async_trait::async_trait;
use chess_core::{Game, GameResult, Termination};
use tokio::sync::mpsc;

fn participants(n: usize) -> Vec<Participant> {
    (0..n)
        .map(|i| Participant {
            label: format!("random-{i}"),
            profile_id: "beginner".into(),
            personality: None,
            model_id: None,
            elo: None,
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_hundred_concurrent_random_games() {
    let config = TournamentConfig {
        name: "stress".into(),
        participants: participants(5),
        games_per_pair: 22, // 10 pairs * 22 = 220 games
        max_concurrency: 256,
        opening_variety: true,
        max_plies: 300,
    };
    let pickers: Vec<Arc<dyn MovePicker>> = (0..5)
        .map(|i| Arc::new(RandomMover::new(i as u64 + 1)) as Arc<dyn MovePicker>)
        .collect();
    let (tx, mut rx) = mpsc::unbounded_channel();
    let runner = TournamentRunner::new(config.clone(), pickers).with_events(tx);
    let handle = tokio::spawn(runner.run());

    let mut live = 0usize;
    let mut max_live = 0usize;
    let mut moves_seen: HashMap<String, Vec<String>> = HashMap::new();
    let mut finished = 0usize;
    while let Some(ev) = rx.recv().await {
        match ev {
            ArenaEvent::GameStarted { .. } => {
                live += 1;
                max_live = max_live.max(live);
            }
            ArenaEvent::Move { game_id, uci, ply, .. } => {
                let v = moves_seen.entry(game_id).or_default();
                v.push(uci);
                assert!(ply as usize >= v.len());
            }
            ArenaEvent::GameFinished(_) => {
                live -= 1;
                finished += 1;
            }
        }
    }
    let outcome = handle.await.unwrap();
    assert_eq!(outcome.status, RunStatus::Finished);
    assert_eq!(outcome.records.len(), 220);
    assert_eq!(finished, 220);
    assert!(max_live >= 200, "only {max_live} games ran concurrently");

    for r in &outcome.records {
        assert!(r.error.is_none(), "{:?}", r.error);
        assert_ne!(r.result, GameResult::Ongoing);
        assert!(r.plies <= 300);
        // replay independently: every move legal, same outcome
        let ucis: Vec<String> = r.moves.iter().map(|m| m.uci.clone()).collect();
        let g = Game::from_uci_moves(&r.start_fen, &ucis)
            .unwrap()
            .with_max_plies(Some(300));
        let o = g.outcome().expect("replayed game is over");
        assert_eq!(o.result, r.result);
        assert_eq!(o.termination, r.termination);
        assert!(matches!(
            r.termination,
            Termination::Checkmate
                | Termination::Stalemate
                | Termination::ThreefoldRepetition
                | Termination::FiftyMoveRule
                | Termination::InsufficientMaterial
                | Termination::MaxPlies
        ));
        if matches!(r.result, GameResult::WhiteWins | GameResult::BlackWins) {
            assert_eq!(r.termination, Termination::Checkmate);
        }
    }

    let labels: Vec<String> = config.participants.iter().map(|p| p.label.clone()).collect();
    let st = compute_standings(&labels, &outcome.records);
    let total_points: f64 = st.iter().map(|s| s.points).sum();
    assert!((total_points - 220.0).abs() < 1e-9);
    let wins: u32 = st.iter().map(|s| s.wins).sum();
    let losses: u32 = st.iter().map(|s| s.losses).sum();
    assert_eq!(wins, losses);
    for s in &st {
        assert_eq!(s.played, 88); // 4 opponents * 22 games
        assert_eq!(s.wins + s.draws + s.losses, s.played);
        assert!((s.points - (s.wins as f64 + 0.5 * s.draws as f64)).abs() < 1e-9);
        assert!(s.elo_ci > 0.0 && s.elo.is_finite());
    }
    let elo_sum: f64 = st.iter().map(|s| s.elo).sum();
    assert!(elo_sum.abs() < 1.0);
}

/// Always answers with an illegal move.
struct IllegalMover;

#[async_trait]
impl MovePicker for IllegalMover {
    async fn pick(&self, _req: &MoveRequest) -> Result<PickedMove, PickError> {
        Ok(PickedMove { uci: "a1a1".into(), think_time_ms: 0 })
    }
}

#[tokio::test]
async fn illegal_move_forfeits() {
    let config = TournamentConfig {
        name: "illegal".into(),
        participants: participants(2),
        games_per_pair: 2,
        max_concurrency: 2,
        opening_variety: false,
        max_plies: 100,
    };
    let pickers: Vec<Arc<dyn MovePicker>> =
        vec![Arc::new(RandomMover::new(7)), Arc::new(IllegalMover)];
    let outcome = TournamentRunner::new(config, pickers).run().await;
    assert_eq!(outcome.status, RunStatus::Finished);
    assert_eq!(outcome.records.len(), 2);
    for r in &outcome.records {
        assert!(r.error.as_deref().unwrap().contains("illegal"));
        // participant 0 wins every game
        let p0_white = r.white == 0;
        assert_eq!(
            r.result,
            if p0_white { GameResult::WhiteWins } else { GameResult::BlackWins }
        );
    }
    let st = compute_standings(&["a".into(), "b".into()], &outcome.records);
    assert_eq!(st[0].participant, 0);
    assert_eq!(st[0].wins, 2);
    assert!(st[0].elo > st[1].elo);
}

struct DownPicker(AtomicUsize);

#[async_trait]
impl MovePicker for DownPicker {
    async fn pick(&self, _req: &MoveRequest) -> Result<PickedMove, PickError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Err(PickError::Unavailable("connection refused".into()))
    }
}

#[tokio::test]
async fn unavailable_picker_fails_tournament() {
    let config = TournamentConfig {
        name: "down".into(),
        participants: participants(2),
        games_per_pair: 2,
        max_concurrency: 2,
        opening_variety: true,
        max_plies: 100,
    };
    let down = Arc::new(DownPicker(AtomicUsize::new(0)));
    let pickers: Vec<Arc<dyn MovePicker>> = vec![down.clone(), down.clone()];
    let mut runner = TournamentRunner::new(config, pickers);
    runner.unavailable_retries = 1;
    let outcome = runner.run().await;
    assert!(matches!(outcome.status, RunStatus::Failed(_)), "{:?}", outcome.status);
    assert!(down.0.load(Ordering::SeqCst) >= 2);
}

#[tokio::test]
async fn cancellation_stops_games() {
    let config = TournamentConfig {
        name: "cancel".into(),
        participants: participants(3),
        games_per_pair: 50,
        max_concurrency: 2,
        opening_variety: true,
        max_plies: 300,
    };
    let pickers: Vec<Arc<dyn MovePicker>> = (0..3)
        .map(|i| Arc::new(RandomMover::new(i)) as Arc<dyn MovePicker>)
        .collect();
    let runner = TournamentRunner::new(config, pickers);
    let cancel = runner.cancel.clone();
    let handle = tokio::spawn(runner.run());
    tokio::time::sleep(std::time::Duration::from_millis(30)).await;
    cancel.cancel();
    let outcome = handle.await.unwrap();
    assert_eq!(outcome.status, RunStatus::Cancelled);
    assert!(outcome.records.len() < 150);
}
