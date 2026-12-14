import { useState } from "react";
import { NavLink, useLocation } from "react-router";
import { MoreHorizontal } from "lucide-react";
import { Dialog, cx } from "@/components/ui";
import { NAV_ITEMS } from "./nav";

export function MobileNav() {
  const [moreOpen, setMoreOpen] = useState(false);
  const loc = useLocation();
  const primary = NAV_ITEMS.filter((i) => i.primary);
  const secondary = NAV_ITEMS.filter((i) => !i.primary);
  const secondaryActive = secondary.some((i) => loc.pathname.startsWith(i.to));
  return (
    <>
      <nav className="mobile-nav" aria-label="Primary">
        {primary.map((item) => (
          <NavLink
            key={item.to}
            to={item.to}
            end={item.to === "/"}
            className={({ isActive }) => cx("mobile-nav__item", isActive && "is-active")}
          >
            <item.icon size={20} strokeWidth={1.8} aria-hidden="true" />
            <span>{item.label}</span>
          </NavLink>
        ))}
        <button
          type="button"
          className={cx("mobile-nav__item", secondaryActive && "is-active")}
          onClick={() => setMoreOpen(true)}
          aria-haspopup="dialog"
        >
          <MoreHorizontal size={20} strokeWidth={1.8} aria-hidden="true" />
          <span>More</span>
        </button>
      </nav>
      <Dialog open={moreOpen} onClose={() => setMoreOpen(false)} title="More" size="sm">
        <ul className="more-list">
          {secondary.map((item) => (
            <li key={item.to}>
              <NavLink
                to={item.to}
                className={({ isActive }) => cx("nav-link", isActive && "is-active")}
                onClick={() => setMoreOpen(false)}
              >
                <item.icon size={18} strokeWidth={1.8} aria-hidden="true" />
                <span className="nav-link__label">{item.label}</span>
              </NavLink>
            </li>
          ))}
        </ul>
      </Dialog>
    </>
  );
}
