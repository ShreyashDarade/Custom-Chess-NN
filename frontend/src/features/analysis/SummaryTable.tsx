import type { Color, GameAnalysis, GameState } from "@/api/types";
import { fmtDec, fmtPct } from "@/lib/format";
import { sideLabel } from "@/lib/gameText";
import { classificationCounts, CLASS_LABEL } from "./analysisTransforms";
import type { MoveClass } from "@/api/types";

const COUNT_ROWS: MoveClass[] = ["best", "excellent", "good", "book", "inaccuracy", "mistake", "blunder"];

/** Per-side summary: accuracy, ACPL, error counts and human-likeness, plus classification counts. */
export function SummaryTable({ analysis, game }: { analysis: GameAnalysis; game: GameState }) {
  const sides: Color[] = ["white", "black"];
  const counts = { white: classificationCounts(analysis, "white"), black: classificationCounts(analysis, "black") };
  const s = analysis.summary;
  return (
    <div className="table-wrap">
      <table className="table table--compact an-summary">
        <thead>
          <tr>
            <th scope="col">
              <span className="sr-only">Metric</span>
            </th>
            {sides.map((c) => (
              <th key={c} scope="col" className="r">
                <span className={`an-side-dot an-side-dot--${c}`} aria-hidden="true" />
                <span className="an-summary__name">{sideLabel(game[c])}</span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          <tr className="an-summary__hero">
            <th scope="row">Accuracy</th>
            {sides.map((c) => (
              <td key={c} className="r">
                {fmtDec(s[c].accuracy)}
              </td>
            ))}
          </tr>
          <tr>
            <th scope="row">Avg centipawn loss</th>
            {sides.map((c) => (
              <td key={c} className="r">
                {Math.round(s[c].acpl)}
              </td>
            ))}
          </tr>
          <tr>
            <th scope="row">Human-likeness</th>
            {sides.map((c) => (
              <td key={c} className="r">
                {s[c].human_likeness === null ? "—" : fmtPct(s[c].human_likeness)}
              </td>
            ))}
          </tr>
          {COUNT_ROWS.map((k) => (
            <tr key={k}>
              <th scope="row">
                <span className={`an-cls-key an-cls-key--${k}`} aria-hidden="true" />
                {CLASS_LABEL[k]}
              </th>
              {sides.map((c) => (
                <td key={c} className="r">
                  {k === "blunder" ? s[c].blunders : k === "mistake" ? s[c].mistakes : k === "inaccuracy" ? s[c].inaccuracies : counts[c][k]}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
