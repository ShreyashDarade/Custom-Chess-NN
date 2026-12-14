//! Server-authoritative chess clock.
//!
//! The clock stores each side's remaining time *at the start of the current turn* plus the
//! absolute wall-clock timestamp (epoch ms) at which the running side's turn began. Live values
//! are always derived from `now`, so a clock restored from the database after a restart keeps
//! running from the stored timestamps.

use serde::{Deserialize, Serialize};
use shakmaty::Color;

/// Live view of a clock, as sent to clients.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClockSnapshot {
    pub base_ms: i64,
    pub increment_ms: i64,
    pub white_ms: i64,
    pub black_ms: i64,
    #[serde(with = "color_opt")]
    pub running: Option<Color>,
    pub server_ts: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Clock {
    pub base_ms: i64,
    pub increment_ms: i64,
    pub white_ms: i64,
    pub black_ms: i64,
    #[serde(with = "color_opt")]
    pub running: Option<Color>,
    /// Epoch ms at which the running side's turn started.
    pub turn_started_at: i64,
    #[serde(with = "color_opt", default)]
    pub flagged: Option<Color>,
}

/// Returned by [`Clock::press`] when the mover had already run out of time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Flagged(pub Color);

impl Clock {
    pub fn new(base_ms: i64, increment_ms: i64) -> Clock {
        let base_ms = base_ms.max(0);
        Clock {
            base_ms,
            increment_ms: increment_ms.max(0),
            white_ms: base_ms,
            black_ms: base_ms,
            running: None,
            turn_started_at: 0,
            flagged: None,
        }
    }

    fn stored(&self, color: Color) -> i64 {
        match color {
            Color::White => self.white_ms,
            Color::Black => self.black_ms,
        }
    }

    fn stored_mut(&mut self, color: Color) -> &mut i64 {
        match color {
            Color::White => &mut self.white_ms,
            Color::Black => &mut self.black_ms,
        }
    }

    /// Starts `color`'s clock at `now`.
    pub fn start(&mut self, color: Color, now: i64) {
        if self.flagged.is_none() {
            self.running = Some(color);
            self.turn_started_at = now;
        }
    }

    /// Remaining time of `color` at `now` (never negative).
    pub fn remaining(&self, color: Color, now: i64) -> i64 {
        let stored = self.stored(color);
        if self.running == Some(color) {
            (stored - (now - self.turn_started_at).max(0)).max(0)
        } else {
            stored.max(0)
        }
    }

    /// Records a move by `mover` at `now`.
    ///
    /// If `mover`'s clock was running, the elapsed time is deducted and the increment added;
    /// a mover whose time had already expired flags instead. If the clock was not running yet
    /// (first moves of a game), nothing is deducted. When `start_opponent` is true the
    /// opponent's clock starts at `now`. Returns the mover's remaining time.
    pub fn press(&mut self, mover: Color, now: i64, start_opponent: bool) -> Result<i64, Flagged> {
        if let Some(f) = self.flagged {
            return Err(Flagged(f));
        }
        if self.running == Some(mover) {
            let rem = self.stored(mover) - (now - self.turn_started_at).max(0);
            if rem <= 0 {
                *self.stored_mut(mover) = 0;
                self.running = None;
                self.flagged = Some(mover);
                return Err(Flagged(mover));
            }
            let inc = self.increment_ms;
            *self.stored_mut(mover) = rem + inc;
        }
        if start_opponent || self.running.is_some() {
            self.running = Some(!mover);
            self.turn_started_at = now;
        } else {
            self.running = None;
        }
        Ok(self.stored(mover))
    }

    /// Side whose flag has fallen at `now`, if any (also records it).
    pub fn check_flag(&mut self, now: i64) -> Option<Color> {
        if let Some(f) = self.flagged {
            return Some(f);
        }
        let side = self.running?;
        if self.remaining(side, now) <= 0 {
            *self.stored_mut(side) = 0;
            self.running = None;
            self.flagged = Some(side);
            return Some(side);
        }
        None
    }

    /// Milliseconds until the running side flags.
    pub fn ms_until_flag(&self, now: i64) -> Option<(Color, i64)> {
        let side = self.running?;
        Some((side, self.remaining(side, now)))
    }

    /// Stops the clock, committing elapsed time of the running side.
    pub fn stop(&mut self, now: i64) {
        if let Some(side) = self.running {
            let rem = self.remaining(side, now);
            *self.stored_mut(side) = rem;
            self.running = None;
        }
    }

    pub fn snapshot(&self, now: i64) -> ClockSnapshot {
        ClockSnapshot {
            base_ms: self.base_ms,
            increment_ms: self.increment_ms,
            white_ms: self.remaining(Color::White, now),
            black_ms: self.remaining(Color::Black, now),
            running: self.running,
            server_ts: now,
        }
    }
}

/// serde helper: `Option<Color>` as `"white" | "black" | null`.
pub mod color_opt {
    use serde::{Deserialize, Deserializer, Serializer};
    use shakmaty::Color;

    pub fn serialize<S: Serializer>(v: &Option<Color>, s: S) -> Result<S::Ok, S::Error> {
        match v {
            Some(c) => s.serialize_str(crate::color_name(*c)),
            None => s.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Color>, D::Error> {
        let v: Option<String> = Option::deserialize(d)?;
        Ok(v.and_then(|s| crate::parse_color(&s)))
    }
}

/// serde helper: `Color` as `"white" | "black"`.
pub mod color_serde {
    use serde::{Deserialize, Deserializer, Serializer, de::Error};
    use shakmaty::Color;

    pub fn serialize<S: Serializer>(v: &Color, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(crate::color_name(*v))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Color, D::Error> {
        let s = String::deserialize(d)?;
        crate::parse_color(&s).ok_or_else(|| D::Error::custom(format!("invalid color '{s}'")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deducts_and_increments() {
        let mut c = Clock::new(60_000, 2_000);
        // first moves untimed
        assert_eq!(c.press(Color::White, 0, false), Ok(60_000));
        assert_eq!(c.press(Color::Black, 1_000, true), Ok(60_000));
        assert_eq!(c.running, Some(Color::White));
        assert_eq!(c.remaining(Color::White, 6_000), 55_000);
        assert_eq!(c.press(Color::White, 6_000, true), Ok(57_000));
        assert_eq!(c.running, Some(Color::Black));
        assert_eq!(c.remaining(Color::Black, 16_000), 50_000);
    }

    #[test]
    fn flags_and_survives_restart() {
        let mut c = Clock::new(10_000, 0);
        c.start(Color::White, 1_000);
        let json = serde_json::to_string(&c).unwrap();
        let mut restored: Clock = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.remaining(Color::White, 5_000), 6_000);
        assert_eq!(restored.ms_until_flag(5_000), Some((Color::White, 6_000)));
        assert_eq!(restored.check_flag(10_999), None);
        assert_eq!(restored.check_flag(11_000), Some(Color::White));
        assert_eq!(restored.press(Color::White, 11_500, true), Err(Flagged(Color::White)));
    }

    #[test]
    fn late_press_flags() {
        let mut c = Clock::new(1_000, 0);
        c.start(Color::Black, 0);
        assert_eq!(c.press(Color::Black, 1_000, true), Err(Flagged(Color::Black)));
        assert_eq!(c.flagged, Some(Color::Black));
    }
}
