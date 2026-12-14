import type { HTMLAttributes, ReactNode } from "react";
import { cx } from "./cx";

export interface PanelProps extends Omit<HTMLAttributes<HTMLElement>, "title"> {
  title?: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  /** Remove body padding (tables, charts that bleed). */
  flush?: boolean;
  as?: "section" | "div" | "article";
}

/** The one card style of the app: hairline border, surface-1, optional header row. */
export function Panel({ title, subtitle, actions, flush, as = "section", className, children, ...rest }: PanelProps) {
  const Tag = as;
  return (
    <Tag className={cx("panel", className)} {...rest}>
      {(title || actions) && (
        <header className="panel__head">
          <div className="panel__titles">
            {title && <h2 className="panel__title">{title}</h2>}
            {subtitle && <p className="panel__subtitle">{subtitle}</p>}
          </div>
          {actions && <div className="panel__actions">{actions}</div>}
        </header>
      )}
      <div className={cx("panel__body", flush && "panel__body--flush")}>{children}</div>
    </Tag>
  );
}
