import type { MoveClass } from "@/api/types";
import { CLASS_GLYPH, CLASS_LABEL } from "./analysisTransforms";

/** Move classification pill: coloured key + label (+ glyph), never colour alone. */
export function ClassBadge({ cls, showGlyph = true }: { cls: MoveClass; showGlyph?: boolean }) {
  const glyph = CLASS_GLYPH[cls];
  return (
    <span className={`an-cls an-cls--${cls}`}>
      <span className="an-cls__key" aria-hidden="true" />
      {CLASS_LABEL[cls]}
      {showGlyph && glyph && <span className="an-cls__glyph">{glyph}</span>}
    </span>
  );
}
