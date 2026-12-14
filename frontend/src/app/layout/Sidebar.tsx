import { NavLink } from "react-router";
import { PanelLeftClose, PanelLeftOpen } from "lucide-react";
import { cx } from "@/components/ui";
import { NAV_ITEMS } from "./nav";
import { Logo } from "./Logo";
import { useHealth } from "../health";

const GROUP_LABEL: Record<string, string> = { play: "Play & study", lab: "AI lab", meta: "" };

export function Sidebar({ collapsed, onToggle }: { collapsed: boolean; onToggle: () => void }) {
  const { mlUp } = useHealth();
  const groups = ["play", "lab", "meta"] as const;
  return (
    <aside className={cx("sidebar", collapsed && "is-collapsed")} aria-label="Primary">
      <div className="sidebar__brand">
        <NavLink to="/" className="sidebar__home" aria-label="Dashboard">
          <Logo collapsed={collapsed} />
        </NavLink>
      </div>
      <nav className="sidebar__nav">
        {groups.map((g) => (
          <div key={g} className="sidebar__group">
            {GROUP_LABEL[g] && !collapsed && <div className="sidebar__group-label">{GROUP_LABEL[g]}</div>}
            <ul>
              {NAV_ITEMS.filter((i) => i.group === g).map((item) => (
                <li key={item.to}>
                  <NavLink
                    to={item.to}
                    end={item.to === "/"}
                    className={({ isActive }) => cx("nav-link", isActive && "is-active")}
                    title={collapsed ? item.label : undefined}
                  >
                    <item.icon size={17} strokeWidth={1.8} aria-hidden="true" />
                    <span className="nav-link__label">{item.label}</span>
                    {item.ml && !mlUp && !collapsed && (
                      <span className="nav-link__warn" title="ML service unavailable">
                        offline
                      </span>
                    )}
                  </NavLink>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </nav>
      <div className="sidebar__foot">
        <button
          type="button"
          className="nav-link sidebar__collapse"
          onClick={onToggle}
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
        >
          {collapsed ? <PanelLeftOpen size={17} strokeWidth={1.8} /> : <PanelLeftClose size={17} strokeWidth={1.8} />}
          <span className="nav-link__label">Collapse</span>
        </button>
      </div>
    </aside>
  );
}
