import { Keyboard, Scale } from "lucide-react";
import { useHealth } from "@/app/health";
import { PieceSvg } from "@/components/board";
import type { PieceType } from "@/components/board/boardLogic";
import { PageHeader, Panel } from "@/components/ui";
import { APP_NAME, APP_TAGLINE } from "@/lib/app";
import { useDocumentTitle } from "@/lib/hooks";
import "./about.css";

const PIECES: PieceType[] = ["k", "q", "r", "b", "n", "p"];

const CREDITS: { name: string; license: string; use: string; href: string }[] = [
  { name: "Facet piece set", license: "Original artwork, same licence as this project", use: "Chess pieces drawn for this app", href: "#pieces" },
  { name: "Geist & Geist Mono", license: "SIL Open Font License 1.1", use: "Typefaces (by Vercel, via Fontsource)", href: "https://github.com/vercel/geist-font" },
  { name: "Lucide", license: "ISC", use: "Icons", href: "https://lucide.dev" },
  { name: "chess.js", license: "BSD-2-Clause", use: "Client-side SAN/FEN parsing and move hints", href: "https://github.com/jhlywa/chess.js" },
  { name: "Recharts", license: "MIT", use: "Charts", href: "https://recharts.org" },
  { name: "React, React Router, TanStack Query", license: "MIT", use: "UI framework, routing, server state", href: "https://react.dev" },
  { name: "Stockfish", license: "GPL-3.0", use: "Engine analysis only (runs server-side, never picks AI moves)", href: "https://stockfishchess.org" },
  { name: "Lichess open database", license: "CC0", use: "Human games used to train the networks and build the opening tree", href: "https://database.lichess.org" },
];

const SHORTCUTS: [string, string][] = [
  ["← / →", "Previous / next move in any move list"],
  ["Home / End", "First / last move"],
  ["F", "Flip the board"],
  ["Arrow keys on the board", "Move the square cursor"],
  ["Enter / Space", "Pick up a piece, then drop it on a target square"],
  ["Esc", "Cancel the selection or promotion"],
];

export default function AboutPage() {
  useDocumentTitle("About");
  const { health } = useHealth();
  return (
    <div className="ab-page">
      <PageHeader title={`About ${APP_NAME}`} description={APP_TAGLINE} />
      <div className="grid-2">
        <Panel title="How the AI works">
          <div className="ab-prose">
            <p>
              Every AI move is chosen by a neural network trained on real human games, conditioned on a target rating and a
              learned playing style. A 1100-rated opponent makes 1100-style moves, mistakes included. Stronger tiers add a small
              search over the same human-like policy, so they behave like people who calculate more, not like an engine.
            </p>
            <p>
              The training lab evolves populations of these networks through self-play, round-robin tournaments and a fixed
              benchmark pool. A challenger only replaces the champion when it is significantly stronger and does not regress.
            </p>
            <p>Stockfish is used only for analysis, puzzles and training metrics.</p>
          </div>
          {health && (
            <dl className="kv ab-version">
              <dt>Server version</dt>
              <dd className="mono">{health.version}</dd>
              <dt>Database</dt>
              <dd>{health.database}</dd>
              <dt>Inference device</dt>
              <dd>{health.ml_service.device ?? "—"}</dd>
            </dl>
          )}
        </Panel>
        <Panel title={<><Keyboard size={15} aria-hidden="true" /> Keyboard</>}>
          <table className="table table--compact">
            <tbody>
              {SHORTCUTS.map(([k, v]) => (
                <tr key={k}>
                  <td>
                    <span className="kbd">{k}</span>
                  </td>
                  <td className="muted" style={{ whiteSpace: "normal" }}>
                    {v}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
      </div>
      <Panel title={<><Scale size={15} aria-hidden="true" /> Credits and licences</>} className="ab-credits" flush>
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th scope="col">Work</th>
                <th scope="col">Used for</th>
                <th scope="col">Licence</th>
              </tr>
            </thead>
            <tbody>
              {CREDITS.map((c) => (
                <tr key={c.name}>
                  <td>
                    <a href={c.href} target={c.href.startsWith("http") ? "_blank" : undefined} rel="noreferrer">
                      {c.name}
                    </a>
                  </td>
                  <td className="muted" style={{ whiteSpace: "normal" }}>
                    {c.use}
                  </td>
                  <td>{c.license}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
      <Panel title="Facet piece set" subtitle="Drawn for this project from simple geometric shapes; no third-party piece artwork is used." id="pieces">
        <div className="ab-pieces">
          {(["w", "b"] as const).map((c) => (
            <div key={c} className={`ab-pieces__row ab-pieces__row--${c}`}>
              {PIECES.map((t) => (
                <span key={t} className="ab-piece">
                  <PieceSvg color={c} type={t} />
                </span>
              ))}
            </div>
          ))}
        </div>
      </Panel>
    </div>
  );
}
