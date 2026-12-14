//! Topic-based fan-out for WebSocket clients (tokio broadcast channels).

use std::sync::Arc;

use dashmap::DashMap;
use serde::Serialize;
use tokio::sync::broadcast;

const CAPACITY: usize = 512;

#[derive(Debug, Default)]
pub struct Hub {
    topics: DashMap<String, broadcast::Sender<Arc<str>>>,
}

impl Hub {
    pub fn subscribe(&self, topic: &str) -> broadcast::Receiver<Arc<str>> {
        self.topics
            .entry(topic.to_string())
            .or_insert_with(|| broadcast::channel(CAPACITY).0)
            .subscribe()
    }

    /// Publishes a JSON message to a topic (no-op when nobody listens).
    pub fn publish<T: Serialize>(&self, topic: &str, msg: &T) {
        let Some(tx) = self.topics.get(topic) else { return };
        if tx.receiver_count() == 0 {
            return;
        }
        match serde_json::to_string(msg) {
            Ok(text) => {
                let _ = tx.send(Arc::from(text));
            }
            Err(e) => tracing::error!(error = %e, topic, "failed to serialise hub message"),
        }
    }

    pub fn has_subscribers(&self, topic: &str) -> bool {
        self.topics
            .get(topic)
            .is_some_and(|tx| tx.receiver_count() > 0)
    }

    /// Drops a topic once its last subscriber has gone.
    pub fn release(&self, topic: &str) {
        self.topics
            .remove_if(topic, |_, tx| tx.receiver_count() == 0);
    }
}

pub fn game_topic(id: &str) -> String {
    format!("game:{id}")
}

pub fn arena_topic(id: &str) -> String {
    format!("arena:{id}")
}
