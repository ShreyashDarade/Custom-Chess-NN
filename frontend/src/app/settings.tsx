import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { readStorage, STORAGE_KEYS, writeStorage } from "@/lib/storage";
import { useMediaQuery } from "@/lib/hooks";

export type ThemePref = "system" | "light" | "dark";
export type BoardTheme = "slate" | "walnut" | "tournament" | "mono";
export const BOARD_THEMES: { id: BoardTheme; label: string; light: string; dark: string }[] = [
  { id: "slate", label: "Slate", light: "#dfe3e8", dark: "#8796a8" },
  { id: "walnut", label: "Walnut", light: "#eedbbd", dark: "#b4855c" },
  { id: "tournament", label: "Tournament", light: "#ebecd0", dark: "#779556" },
  { id: "mono", label: "Mono", light: "#d9d9d6", dark: "#9a9a96" },
];

interface Settings {
  theme: ThemePref;
  resolvedTheme: "light" | "dark";
  setTheme: (t: ThemePref) => void;
  boardTheme: BoardTheme;
  setBoardTheme: (b: BoardTheme) => void;
  showCoords: boolean;
  setShowCoords: (v: boolean) => void;
}

const SettingsContext = createContext<Settings | null>(null);

const isTheme = (v: unknown): v is ThemePref => v === "system" || v === "light" || v === "dark";
const isBoard = (v: unknown): v is BoardTheme => BOARD_THEMES.some((b) => b.id === v);

export function SettingsProvider({ children }: { children: ReactNode }) {
  const [theme, setThemeState] = useState<ThemePref>(() => readStorage(STORAGE_KEYS.theme, "system", isTheme));
  const [boardTheme, setBoardState] = useState<BoardTheme>(() => readStorage(STORAGE_KEYS.boardTheme, "slate", isBoard));
  const [showCoords, setCoordsState] = useState<boolean>(() =>
    readStorage(STORAGE_KEYS.showCoords, true, (v): v is boolean => typeof v === "boolean"),
  );
  const systemDark = useMediaQuery("(prefers-color-scheme: dark)");
  const resolvedTheme = theme === "system" ? (systemDark ? "dark" : "light") : theme;

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", resolvedTheme);
  }, [resolvedTheme]);
  useEffect(() => {
    document.documentElement.setAttribute("data-board", boardTheme);
  }, [boardTheme]);

  const setTheme = useCallback((t: ThemePref) => {
    setThemeState(t);
    writeStorage(STORAGE_KEYS.theme, t);
  }, []);
  const setBoardTheme = useCallback((b: BoardTheme) => {
    setBoardState(b);
    writeStorage(STORAGE_KEYS.boardTheme, b);
  }, []);
  const setShowCoords = useCallback((v: boolean) => {
    setCoordsState(v);
    writeStorage(STORAGE_KEYS.showCoords, v);
  }, []);

  const value = useMemo(
    () => ({ theme, resolvedTheme, setTheme, boardTheme, setBoardTheme, showCoords, setShowCoords }),
    [theme, resolvedTheme, setTheme, boardTheme, setBoardTheme, showCoords, setShowCoords],
  );
  return <SettingsContext.Provider value={value}>{children}</SettingsContext.Provider>;
}

export function useSettings(): Settings {
  const ctx = useContext(SettingsContext);
  if (!ctx) throw new Error("useSettings must be used inside SettingsProvider");
  return ctx;
}
