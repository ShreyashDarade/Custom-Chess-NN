import { useId, useRef, type KeyboardEvent, type ReactNode } from "react";
import { cx } from "./cx";

export interface SegmentOption<T extends string> {
  value: T;
  label: ReactNode;
  disabled?: boolean;
  title?: string;
}

/** Radio-group segmented control with arrow-key navigation. */
export function Segmented<T extends string>({
  value,
  onChange,
  options,
  label,
  size = "md",
  block,
}: {
  value: T;
  onChange: (v: T) => void;
  options: SegmentOption<T>[];
  label: string;
  size?: "sm" | "md";
  block?: boolean;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const name = useId();
  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    const enabled = options.filter((o) => !o.disabled);
    const i = enabled.findIndex((o) => o.value === value);
    let next = -1;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = (i + 1) % enabled.length;
    if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = (i - 1 + enabled.length) % enabled.length;
    if (next >= 0) {
      e.preventDefault();
      onChange(enabled[next].value);
      const btns = ref.current?.querySelectorAll<HTMLButtonElement>("button[role=radio]:not(:disabled)");
      btns?.[next]?.focus();
    }
  };
  return (
    <div
      ref={ref}
      role="radiogroup"
      aria-label={label}
      className={cx("segmented", `segmented--${size}`, block && "segmented--block")}
      onKeyDown={onKey}
      data-name={name}
    >
      {options.map((o) => {
        const checked = o.value === value;
        return (
          <button
            key={o.value}
            type="button"
            role="radio"
            aria-checked={checked}
            tabIndex={checked ? 0 : -1}
            disabled={o.disabled}
            title={o.title}
            className={cx("segmented__item", checked && "is-active")}
            onClick={() => onChange(o.value)}
          >
            {o.label}
          </button>
        );
      })}
    </div>
  );
}
