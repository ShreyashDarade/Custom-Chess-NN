import { ProgressBar } from "@/components/ui";

/** Labelled utilisation meter; turns warning/critical-toned label above thresholds (icon-free, text carries the value). */
export function Meter({ label, value, max, display }: { label: string; value: number; max: number; display: string }) {
  const frac = max > 0 ? value / max : 0;
  const tone = frac >= 0.9 ? "brass" : "accent";
  return (
    <div className="tr-meter">
      <div className="tr-meter__head">
        <span className="tr-meter__label">{label}</span>
        <span className="tr-meter__value num">{display}</span>
      </div>
      <ProgressBar value={frac} label={`${label} ${display}`} tone={tone} size="sm" />
    </div>
  );
}
