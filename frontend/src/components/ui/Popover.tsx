import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { cx } from "./cx";

/** Disclosure popover: trigger button + floating panel. Closes on outside click and Escape. */
export function Popover({
  trigger,
  triggerLabel,
  children,
  align = "end",
  triggerClassName,
  panelClassName,
}: {
  trigger: ReactNode;
  triggerLabel: string;
  children: ReactNode | ((close: () => void) => ReactNode);
  align?: "start" | "end";
  triggerClassName?: string;
  panelClassName?: string;
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  const btnRef = useRef<HTMLButtonElement>(null);
  const id = useId();
  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent) => {
      if (!ref.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
        btnRef.current?.focus();
      }
    };
    document.addEventListener("pointerdown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);
  const close = () => setOpen(false);
  return (
    <div className="popover" ref={ref}>
      <button
        ref={btnRef}
        type="button"
        className={cx("popover__trigger", triggerClassName)}
        aria-expanded={open}
        aria-controls={id}
        aria-label={triggerLabel}
        title={triggerLabel}
        onClick={() => setOpen((o) => !o)}
      >
        {trigger}
      </button>
      {open && (
        <div id={id} className={cx("popover__panel", `popover__panel--${align}`, panelClassName)}>
          {typeof children === "function" ? children(close) : children}
        </div>
      )}
    </div>
  );
}
