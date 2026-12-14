import { useMemo } from "react";
import type { MoveClass } from "@/api/types";
import { useSettings } from "@/app/settings";
import { MOVE_CLASSES } from "./analysisTransforms";

/** Resolved classification colours for SVG charts (CSS variables don't work in SVG attributes everywhere). */
export function useClassColors(): Record<MoveClass, string> {
  const { resolvedTheme } = useSettings();
  return useMemo(() => {
    const s = getComputedStyle(document.documentElement);
    const out = {} as Record<MoveClass, string>;
    for (const c of MOVE_CLASSES) out[c] = s.getPropertyValue(`--cls-${c}`).trim() || "#888888";
    return out;
    // resolvedTheme is the cache key: colours change with the theme.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resolvedTheme]);
}
