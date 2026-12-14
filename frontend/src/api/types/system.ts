export interface Health {
  status: "ok" | "degraded";
  version: string;
  database: "postgres" | "sqlite";
  ml_service: { status: "up" | "down"; device?: string; default_model_id?: string; error?: string };
  stockfish: { available: boolean; name?: string };
  /** Public demo deployment: training, tournaments and model changes are disabled server-side. */
  public_mode?: boolean;
}
