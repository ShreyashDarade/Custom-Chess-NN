//! AI opponent catalog (skill tiers + personalities) with a short-lived cache.

use std::sync::Arc;
use std::time::{Duration, Instant};

use ml_client::{MlError, OpponentCatalog};

use crate::app::App;
use crate::error::{ApiError, ApiResult};
use crate::models::{AiSpec, Side, SideKind};

const CACHE_TTL: Duration = Duration::from_secs(30);

/// Default conditioning Elo per tier, used only when the ML catalog does not say otherwise.
pub fn fallback_elo(profile_id: &str) -> Option<i32> {
    Some(match profile_id {
        "beginner" => 600,
        "casual" => 1000,
        "intermediate" => 1400,
        "advanced" => 1800,
        "expert" => 2100,
        "master" => 2400,
        _ => return None,
    })
}

fn title_case(s: &str) -> String {
    s.split(['_', '-', ' '])
        .filter(|w| !w.is_empty())
        .map(|w| {
            let mut c = w.chars();
            match c.next() {
                Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

impl App {
    /// Opponent catalog from the ML service (cached for 30 s; a stale copy is served if the
    /// service is down).
    pub async fn catalog(&self) -> Result<OpponentCatalog, MlError> {
        if let Some((at, c)) = self.catalog_cache.lock().expect("catalog lock").as_ref()
            && at.elapsed() < CACHE_TTL
        {
            return Ok(c.clone());
        }
        match self.ml.opponent_catalog().await {
            Ok(c) => {
                *self.catalog_cache.lock().expect("catalog lock") = Some((Instant::now(), c.clone()));
                Ok(c)
            }
            Err(e) => {
                if let Some((_, c)) = self.catalog_cache.lock().expect("catalog lock").as_ref() {
                    return Ok(c.clone());
                }
                Err(e)
            }
        }
    }

    /// Validates an [`AiSpec`] against the catalog and builds the AI [`Side`].
    pub async fn resolve_ai(self: &Arc<Self>, spec: &AiSpec) -> ApiResult<Side> {
        let profile_id = spec.profile_id.trim().to_string();
        if profile_id.is_empty() {
            return Err(ApiError::bad_request("ai.profile_id is required"));
        }
        let catalog = self.catalog().await.map_err(ApiError::from)?;
        let personality = spec
            .personality
            .as_ref()
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty());
        let (label, default_elo) = match catalog.tiers.iter().find(|t| t.id == profile_id) {
            Some(t) => {
                let elo = if t.conditioning_elo > 0 {
                    t.conditioning_elo
                } else if t.default_elo > 0 {
                    t.default_elo
                } else {
                    fallback_elo(&profile_id).unwrap_or(1500)
                };
                let label = if t.label.is_empty() { title_case(&t.id) } else { t.label.clone() };
                (label, elo)
            }
            None if catalog.tiers.is_empty() && fallback_elo(&profile_id).is_some() => {
                (title_case(&profile_id), fallback_elo(&profile_id).unwrap_or(1500))
            }
            None => {
                return Err(ApiError::bad_request(format!(
                    "unknown profile_id '{profile_id}'"
                )));
            }
        };
        let personality_label = match &personality {
            Some(p) => {
                if !catalog.personalities.is_empty()
                    && !catalog.personalities.iter().any(|x| &x.id == p)
                {
                    return Err(ApiError::bad_request(format!("unknown personality '{p}'")));
                }
                Some(
                    catalog
                        .personalities
                        .iter()
                        .find(|x| &x.id == p)
                        .map(|x| x.label.clone())
                        .filter(|l| !l.is_empty())
                        .unwrap_or_else(|| title_case(p)),
                )
            }
            None => None,
        };
        let elo = spec.elo.unwrap_or(default_elo);
        if !(100..=3500).contains(&elo) {
            return Err(ApiError::bad_request("ai.elo must be within 100..3500"));
        }
        let name = match personality_label {
            Some(pl) => format!("{label} AI · {pl}"),
            None => format!("{label} AI"),
        };
        Ok(Side {
            kind: SideKind::Ai,
            name,
            player_id: None,
            profile_id: Some(profile_id),
            personality,
            model_id: spec.model_id.clone().filter(|m| !m.trim().is_empty()),
            elo,
        })
    }
}
