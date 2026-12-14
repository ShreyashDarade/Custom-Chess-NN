import type { ReactNode } from "react";
import { AlertTriangle, CloudOff, Inbox, RotateCw } from "lucide-react";
import { Button } from "./Button";
import { Spinner } from "./Spinner";
import { errorMessage, isApiError } from "@/api/client";
import { cx } from "./cx";

export function EmptyState({
  icon,
  title,
  children,
  action,
  compact,
}: {
  icon?: ReactNode;
  title: string;
  children?: ReactNode;
  action?: ReactNode;
  compact?: boolean;
}) {
  return (
    <div className={cx("state", compact && "state--compact")}>
      <div className="state__icon" aria-hidden="true">
        {icon ?? <Inbox size={18} />}
      </div>
      <p className="state__title">{title}</p>
      {children && <div className="state__body">{children}</div>}
      {action && <div className="state__action">{action}</div>}
    </div>
  );
}

export function ErrorState({
  error,
  title,
  onRetry,
  compact,
}: {
  error: unknown;
  title?: string;
  onRetry?: () => void;
  compact?: boolean;
}) {
  const ml = isApiError(error) && error.isMlUnavailable;
  return (
    <div className={cx("state state--error", compact && "state--compact")} role="alert">
      <div className="state__icon" aria-hidden="true">
        {ml ? <CloudOff size={18} /> : <AlertTriangle size={18} />}
      </div>
      <p className="state__title">{title ?? (ml ? "ML service unavailable" : "Couldn't load this")}</p>
      <div className="state__body">{errorMessage(error)}</div>
      {onRetry && (
        <div className="state__action">
          <Button size="sm" icon={<RotateCw size={14} />} onClick={onRetry}>
            Try again
          </Button>
        </div>
      )}
    </div>
  );
}

export function LoadingState({ label = "Loading", compact }: { label?: string; compact?: boolean }) {
  return (
    <div className={cx("state state--loading", compact && "state--compact")} role="status" aria-live="polite">
      <Spinner size={18} />
      <span className="state__body">{label}…</span>
    </div>
  );
}

export function Skeleton({ height = 16, width = "100%", radius }: { height?: number | string; width?: number | string; radius?: number }) {
  return <span className="skeleton" style={{ height, width, borderRadius: radius }} aria-hidden="true" />;
}
