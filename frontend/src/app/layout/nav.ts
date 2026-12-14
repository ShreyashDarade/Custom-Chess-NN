import {
  BookOpen,
  Boxes,
  Dna,
  Info,
  LayoutDashboard,
  Microscope,
  Puzzle,
  Swords,
  Trophy,
  type LucideIcon,
} from "lucide-react";

export interface NavItem {
  to: string;
  label: string;
  icon: LucideIcon;
  /** Shown in the mobile tab bar (others go under "More"). */
  primary?: boolean;
  group: "play" | "lab" | "meta";
  /** Needs the ML service. */
  ml?: boolean;
}

export const NAV_ITEMS: NavItem[] = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, primary: true, group: "play" },
  { to: "/play", label: "Play", icon: Swords, primary: true, group: "play", ml: true },
  { to: "/puzzles", label: "Puzzles", icon: Puzzle, primary: true, group: "play" },
  { to: "/analysis", label: "Analysis", icon: Microscope, primary: true, group: "play" },
  { to: "/openings", label: "Openings", icon: BookOpen, group: "play" },
  { to: "/arena", label: "Arena", icon: Trophy, group: "lab", ml: true },
  { to: "/training", label: "Training", icon: Dna, group: "lab", ml: true },
  { to: "/models", label: "Models", icon: Boxes, group: "lab", ml: true },
  { to: "/about", label: "About", icon: Info, group: "meta" },
];
