import { useId } from "react";
import type { TimeControl } from "@/api/types";
import { Field, Input, cx } from "@/components/ui";
import { TIME_PRESETS, timeControlLabel } from "@/lib/clock";

export type TimeChoice = { kind: "preset"; id: string } | { kind: "custom"; minutes: number; increment: number } | { kind: "untimed" };

export function timeChoiceToControl(c: TimeChoice): TimeControl | null {
  if (c.kind === "untimed") return null;
  if (c.kind === "custom") return { base_ms: Math.round(c.minutes * 60000), increment_ms: Math.round(c.increment * 1000) };
  const p = TIME_PRESETS.find((x) => x.id === c.id) ?? TIME_PRESETS[5];
  return { base_ms: p.base_ms, increment_ms: p.increment_ms };
}

export function TimeControlPicker({ value, onChange }: { value: TimeChoice; onChange: (c: TimeChoice) => void }) {
  const minId = useId();
  const incId = useId();
  const categories = ["Bullet", "Blitz", "Rapid", "Classical"] as const;
  const custom = value.kind === "custom" ? value : { kind: "custom" as const, minutes: 10, increment: 5 };
  return (
    <div className="stack stack--sm">
      <div className="pl-tc-grid" role="radiogroup" aria-label="Time control">
        {categories.map((cat) =>
          TIME_PRESETS.filter((p) => p.category === cat).map((p) => {
            const checked = value.kind === "preset" && value.id === p.id;
            return (
              <button
                key={p.id}
                type="button"
                role="radio"
                aria-checked={checked}
                className={cx("pl-tc", checked && "is-active")}
                onClick={() => onChange({ kind: "preset", id: p.id })}
              >
                <span className="pl-tc__label num">{p.label}</span>
                <span className="pl-tc__cat">{p.category}</span>
              </button>
            );
          }),
        )}
        <button
          type="button"
          role="radio"
          aria-checked={value.kind === "custom"}
          className={cx("pl-tc", value.kind === "custom" && "is-active")}
          onClick={() => onChange(custom)}
        >
          <span className="pl-tc__label">Custom</span>
          <span className="pl-tc__cat num">{value.kind === "custom" ? timeControlLabel(custom.minutes * 60000, custom.increment * 1000) : "…"}</span>
        </button>
        <button
          type="button"
          role="radio"
          aria-checked={value.kind === "untimed"}
          className={cx("pl-tc", value.kind === "untimed" && "is-active")}
          onClick={() => onChange({ kind: "untimed" })}
        >
          <span className="pl-tc__label">∞</span>
          <span className="pl-tc__cat">Untimed</span>
        </button>
      </div>
      {value.kind === "custom" && (
        <div className="grid-2">
          <Field label="Minutes per side" htmlFor={minId}>
            <Input
              id={minId}
              type="number"
              min={0.25}
              max={180}
              step={0.25}
              value={value.minutes}
              onChange={(e) => onChange({ ...value, minutes: Math.max(0.25, Math.min(180, Number(e.target.value) || 0.25)) })}
            />
          </Field>
          <Field label="Increment (seconds)" htmlFor={incId}>
            <Input
              id={incId}
              type="number"
              min={0}
              max={180}
              value={value.increment}
              onChange={(e) => onChange({ ...value, increment: Math.max(0, Math.min(180, Number(e.target.value) || 0)) })}
            />
          </Field>
        </div>
      )}
    </div>
  );
}
