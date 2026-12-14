import type { Opening } from "./games";

export interface ExplorerMove {
  uci: string;
  san: string;
  games: number;
  white_win_rate: number;
  draw_rate: number;
  black_win_rate: number;
  avg_elo: number;
}

export interface OpeningExplorer {
  fen: string;
  opening: Opening | null;
  total_games: number;
  moves: ExplorerMove[];
}
