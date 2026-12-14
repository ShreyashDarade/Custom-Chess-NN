import type { ReactNode } from "react";
import { cx } from "./cx";

export interface KpiTileProps {
  label: string;
  value: ReactNode;
  sub?: ReactNode;
  icon?: ReactNode;
  tone?: "default" | "brass" | "accent";
  trend?: ReactNode;
}

/** Stat tile: label · value · optional sub line and sparkline. */
export function KpiTile({ label, value, sub, icon, tone = "default", trend }: KpiTileProps) {
  return (
    <div className={cx("kpi", tone !== "default" && `kpi--${tone}`)}>
      <div className="kpi__label">
        {icon && <span className="kpi__icon" aria-hidden="true">{icon}</span>}
        {label}
      </div>
      <div className="kpi__value">{value}</div>
      {sub && <div className="kpi__sub">{sub}</div>}
      {trend && <div className="kpi__trend">{trend}</div>}
    </div>
  );
}
