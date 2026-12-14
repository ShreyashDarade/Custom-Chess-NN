import {
  forwardRef,
  useId,
  type InputHTMLAttributes,
  type ReactNode,
  type SelectHTMLAttributes,
  type TextareaHTMLAttributes,
} from "react";
import { cx } from "./cx";

export function Field({
  label,
  hint,
  error,
  children,
  htmlFor,
  className,
  inline,
}: {
  label: ReactNode;
  hint?: ReactNode;
  error?: ReactNode;
  children: ReactNode;
  htmlFor?: string;
  className?: string;
  inline?: boolean;
}) {
  return (
    <div className={cx("field", inline && "field--inline", error ? "field--error" : undefined, className)}>
      <label className="field__label" htmlFor={htmlFor}>
        {label}
      </label>
      {children}
      {error ? (
        <p className="field__error" role="alert">
          {error}
        </p>
      ) : (
        hint && <p className="field__hint">{hint}</p>
      )}
    </div>
  );
}

export const Input = forwardRef<HTMLInputElement, InputHTMLAttributes<HTMLInputElement>>(function Input(
  { className, ...rest },
  ref,
) {
  return <input ref={ref} className={cx("input", className)} {...rest} />;
});

export const Textarea = forwardRef<HTMLTextAreaElement, TextareaHTMLAttributes<HTMLTextAreaElement>>(
  function Textarea({ className, ...rest }, ref) {
    return <textarea ref={ref} className={cx("input textarea", className)} {...rest} />;
  },
);

export const Select = forwardRef<HTMLSelectElement, SelectHTMLAttributes<HTMLSelectElement>>(function Select(
  { className, children, ...rest },
  ref,
) {
  return (
    <select ref={ref} className={cx("input select", className)} {...rest}>
      {children}
    </select>
  );
});

export function Switch({
  checked,
  onChange,
  label,
  description,
  disabled,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  label: ReactNode;
  description?: ReactNode;
  disabled?: boolean;
}) {
  const id = useId();
  return (
    <div className={cx("switch-row", disabled && "is-disabled")}>
      <button
        id={id}
        type="button"
        role="switch"
        aria-checked={checked}
        disabled={disabled}
        className="switch"
        onClick={() => onChange(!checked)}
      >
        <span className="switch__thumb" />
      </button>
      <label htmlFor={id} className="switch-row__text">
        <span className="switch-row__label">{label}</span>
        {description && <span className="switch-row__desc">{description}</span>}
      </label>
    </div>
  );
}

/** Numeric field with optional linked range slider. Keeps raw text while editing. */
export function NumberField({
  label,
  value,
  onChange,
  min,
  max,
  step = 1,
  hint,
  slider,
  suffix,
  id: idProp,
}: {
  label: ReactNode;
  value: number;
  onChange: (v: number) => void;
  min?: number;
  max?: number;
  step?: number;
  hint?: ReactNode;
  slider?: boolean;
  suffix?: string;
  id?: string;
}) {
  const autoId = useId();
  const id = idProp ?? autoId;
  const clamp = (v: number) => {
    let r = v;
    if (min !== undefined) r = Math.max(min, r);
    if (max !== undefined) r = Math.min(max, r);
    return r;
  };
  return (
    <Field label={label} hint={hint} htmlFor={id}>
      <div className={cx("number-field", slider && "number-field--slider")}>
        {slider && min !== undefined && max !== undefined && (
          <input
            type="range"
            className="range"
            aria-hidden="true"
            tabIndex={-1}
            min={min}
            max={max}
            step={step}
            value={value}
            onChange={(e) => onChange(clamp(Number(e.target.value)))}
          />
        )}
        <div className="number-field__input">
          <input
            id={id}
            type="number"
            className="input num"
            inputMode="decimal"
            min={min}
            max={max}
            step={step}
            value={Number.isFinite(value) ? value : ""}
            onChange={(e) => {
              const v = e.target.value === "" ? NaN : Number(e.target.value);
              if (Number.isFinite(v)) onChange(v);
            }}
            onBlur={(e) => {
              const v = Number(e.target.value);
              onChange(Number.isFinite(v) ? clamp(v) : (min ?? 0));
            }}
          />
          {suffix && <span className="number-field__suffix">{suffix}</span>}
        </div>
      </div>
    </Field>
  );
}
