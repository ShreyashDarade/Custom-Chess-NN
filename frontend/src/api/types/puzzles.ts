/** Lichess convention: moves[0] is the opponent's setup move; the solver plays moves[1], [3], ... */
export interface Puzzle {
  id: string;
  fen: string;
  moves: string[];
  rating: number;
  themes: string[];
}

export interface PuzzleTheme {
  theme: string;
  count: number;
}

export interface PuzzleAttemptRequest {
  player_id: string;
  solved: boolean;
  time_ms: number;
}

export interface PuzzleAttemptResponse {
  player_puzzle_rating: number;
  delta: number;
}
