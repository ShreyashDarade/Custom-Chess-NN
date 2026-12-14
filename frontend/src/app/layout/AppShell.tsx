import { Suspense, useState } from "react";
import { Link, Outlet, useLocation } from "react-router";
import { CloudOff, Globe, ServerCrash } from "lucide-react";
import { LoadingState, cx } from "@/components/ui";
import { readStorage, STORAGE_KEYS, writeStorage } from "@/lib/storage";
import { useMediaQuery } from "@/lib/hooks";
import { Sidebar } from "./Sidebar";
import { MobileNav } from "./MobileNav";
import { HealthIndicator } from "./HealthIndicator";
import { SettingsMenu } from "./SettingsMenu";
import { PlayerSwitcher } from "./PlayerSwitcher";
import { LogoMark } from "./Logo";
import { useHealth } from "../health";
import { RouteErrorBoundary } from "../RouteErrorBoundary";

function DegradedBanner() {
  const { pending, serverUp, mlUp, health, publicMode } = useHealth();
  if (pending) return null;
  if (!serverUp)
    return (
      <div className="banner banner--danger shell-banner" role="status">
        <ServerCrash size={16} aria-hidden="true" />
        <span className="banner__text">
          Can't reach the API server at <span className="mono">/api</span>. Start <span className="mono">chess-server</span>; this page will reconnect automatically.
        </span>
      </div>
    );
  if (!mlUp)
    return (
      <div className="banner banner--warning shell-banner" role="status">
        <CloudOff size={16} aria-hidden="true" />
        <span className="banner__text">
          ML service unavailable{health?.ml_service.error ? ` (${health.ml_service.error})` : ""}. AI opponents, training and neural
          analysis are paused; Stockfish analysis, openings and puzzles still work.
        </span>
      </div>
    );
  if (publicMode)
    return (
      <div className="banner banner--info shell-banner" role="status">
        <Globe size={16} aria-hidden="true" />
        <span className="banner__text">
          Public demo: play, coach mode, analysis, openings and puzzles are open. Training, tournaments and model changes are
          disabled.
        </span>
      </div>
    );
  return null;
}

export function AppShell() {
  const isMobile = useMediaQuery("(max-width: 760px)");
  const isTablet = useMediaQuery("(max-width: 1100px)");
  const [userCollapsed, setUserCollapsed] = useState<boolean>(() =>
    readStorage(STORAGE_KEYS.sidebarCollapsed, false, (v): v is boolean => typeof v === "boolean"),
  );
  const collapsed = isTablet || userCollapsed;
  const loc = useLocation();
  return (
    <div className={cx("shell", collapsed && "shell--collapsed")}>
      <a href="#main" className="skip-link">
        Skip to content
      </a>
      {!isMobile && (
        <Sidebar
          collapsed={collapsed}
          onToggle={() => {
            const v = !userCollapsed;
            setUserCollapsed(v);
            writeStorage(STORAGE_KEYS.sidebarCollapsed, v);
          }}
        />
      )}
      <div className="shell__main">
        <header className="topbar">
          {isMobile && (
            <Link to="/" className="topbar__logo" aria-label="Dashboard">
              <LogoMark size={26} />
            </Link>
          )}
          <div className="topbar__spacer" />
          <HealthIndicator />
          <PlayerSwitcher />
          <SettingsMenu />
        </header>
        <DegradedBanner />
        <main id="main" className="content" tabIndex={-1}>
          <RouteErrorBoundary key={loc.pathname}>
            <Suspense fallback={<LoadingState label="Loading page" />}>
              <Outlet />
            </Suspense>
          </RouteErrorBoundary>
        </main>
      </div>
      {isMobile && <MobileNav />}
    </div>
  );
}
