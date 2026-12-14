"""Skill tiers and personality catalogue shared by training, inference and evaluation."""

from __future__ import annotations

NUM_PERSONALITIES = 8
NUM_SKILL_TIERS = 6
DEFAULT_PERSONALITY = "balanced_tournament"

PERSONALITIES: tuple[str, ...] = (
    "aggressive_attacker",
    "defensive_positional",
    "tactical_specialist",
    "counterattacking",
    "endgame_specialist",
    "solid_positional",
    "unpredictable_club",
    "balanced_tournament",
)
PERSONALITY_TO_ID: dict[str, int] = {name: i for i, name in enumerate(PERSONALITIES)}

PERSONALITY_METADATA: dict[str, dict[str, str]] = {
    "aggressive_attacker": {
        "label": "Aggressive Attacker",
        "description": "Seeks king-side attacks, open lines, sharp pawn storms, and active initiative.",
    },
    "defensive_positional": {
        "label": "Defensive Positional",
        "description": "Prioritizes king safety, solid pawn chains, prophylaxis, and neutralizing threats.",
    },
    "tactical_specialist": {
        "label": "Tactical Specialist",
        "description": "Targets forcing continuations, pins, forks, discovered attacks, and concrete calculation.",
    },
    "counterattacking": {
        "label": "Counterattacking",
        "description": "Absorbs pressure calmly and strikes with dynamic pawn breaks and counter-threats.",
    },
    "endgame_specialist": {
        "label": "Endgame Specialist",
        "description": "Favors clean structural exchanges and accurate king/pawn/rook endgame conversion.",
    },
    "solid_positional": {
        "label": "Solid Positional",
        "description": "Builds harmonious piece placement, outpost control, and low-volatility maneuvering.",
    },
    "unpredictable_club": {
        "label": "Unpredictable Club",
        "description": "Explores off-beat sidelines, creative imbalances, and practical human complications.",
    },
    "balanced_tournament": {
        "label": "Balanced Tournament",
        "description": "Adapts cleanly across opening preparation, middlegame tactics, and endgame technique.",
    },
}

SKILL_TIERS: tuple[dict, ...] = (
    {"id": "beginner", "tier_idx": 0, "label": "Beginner", "elo_min": 400, "elo_max": 800, "default_elo": 600},
    {"id": "casual", "tier_idx": 1, "label": "Casual", "elo_min": 800, "elo_max": 1200, "default_elo": 1000},
    {"id": "intermediate", "tier_idx": 2, "label": "Intermediate", "elo_min": 1200, "elo_max": 1600, "default_elo": 1400},
    {"id": "advanced", "tier_idx": 3, "label": "Advanced", "elo_min": 1600, "elo_max": 2000, "default_elo": 1800},
    {"id": "expert", "tier_idx": 4, "label": "Expert", "elo_min": 2000, "elo_max": 2200, "default_elo": 2100},
    {"id": "master", "tier_idx": 5, "label": "Master", "elo_min": 2200, "elo_max": 2600, "default_elo": 2350},
)
TIER_BY_ID: dict[str, dict] = {t["id"]: t for t in SKILL_TIERS}


def elo_to_tier_idx(elo: float) -> int:
    if elo < 800:
        return 0
    if elo < 1200:
        return 1
    if elo < 1600:
        return 2
    if elo < 2000:
        return 3
    if elo < 2200:
        return 4
    return 5


def personality_id(name_or_id: str | int | None) -> int:
    """Map a personality name (or int) to its embedding index; unknown -> balanced_tournament."""
    if name_or_id is None or name_or_id == "":
        return PERSONALITY_TO_ID[DEFAULT_PERSONALITY]
    if isinstance(name_or_id, int):
        return name_or_id % NUM_PERSONALITIES
    return PERSONALITY_TO_ID.get(name_or_id, PERSONALITY_TO_ID[DEFAULT_PERSONALITY])


def tier_for_elo(elo: float) -> dict:
    return SKILL_TIERS[elo_to_tier_idx(elo)]
