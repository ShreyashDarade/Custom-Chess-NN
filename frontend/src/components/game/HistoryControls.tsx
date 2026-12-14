import { useEffect } from "react";
import { ChevronFirst, ChevronLast, ChevronLeft, ChevronRight, FlipVertical2 } from "lucide-react";
import { IconButton } from "@/components/ui";

/** First/prev/next/last + flip, with global ←/→/Home/End/F shortcuts (ignored while typing). */
export function HistoryControls({
  ply,
  maxPly,
  onChange,
  onFlip,
  enableShortcuts = true,
}: {
  ply: number;
  maxPly: number;
  onChange: (ply: number) => void;
  onFlip?: () => void;
  enableShortcuts?: boolean;
}) {
  useEffect(() => {
    if (!enableShortcuts) return;
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (t && (t.closest("input, textarea, select, [contenteditable=true], [role=grid], dialog[open]") || e.metaKey || e.ctrlKey || e.altKey))
        return;
      if (e.key === "ArrowLeft") onChange(Math.max(0, ply - 1));
      else if (e.key === "ArrowRight") onChange(Math.min(maxPly, ply + 1));
      else if (e.key === "Home") onChange(0);
      else if (e.key === "End") onChange(maxPly);
      else if ((e.key === "f" || e.key === "F") && onFlip) onFlip();
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [ply, maxPly, onChange, onFlip, enableShortcuts]);

  return (
    <div className="history-controls" role="toolbar" aria-label="Move navigation">
      <IconButton label="First move (Home)" icon={<ChevronFirst size={17} />} onClick={() => onChange(0)} disabled={ply === 0} />
      <IconButton label="Previous move (←)" icon={<ChevronLeft size={17} />} onClick={() => onChange(Math.max(0, ply - 1))} disabled={ply === 0} />
      <IconButton
        label="Next move (→)"
        icon={<ChevronRight size={17} />}
        onClick={() => onChange(Math.min(maxPly, ply + 1))}
        disabled={ply >= maxPly}
      />
      <IconButton label="Last move (End)" icon={<ChevronLast size={17} />} onClick={() => onChange(maxPly)} disabled={ply >= maxPly} />
      {onFlip && (
        <>
          <span className="history-controls__sep" aria-hidden="true" />
          <IconButton label="Flip board (F)" icon={<FlipVertical2 size={16} />} onClick={onFlip} />
        </>
      )}
    </div>
  );
}
