import { APP_NAME } from "@/lib/app";

export function LogoMark({ size = 24 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true" className="logo-mark">
      <rect width="32" height="32" rx="7" fill="var(--surface-3)" />
      <path d="M8 8h8v8H8zM16 16h8v8h-8z" fill="var(--brass)" />
      <path d="M16 8h8v8h-8zM8 16h8v8H8z" fill="var(--text-1)" />
    </svg>
  );
}

export function Logo({ collapsed }: { collapsed?: boolean }) {
  return (
    <span className="logo">
      <LogoMark />
      {!collapsed && <span className="logo__text">{APP_NAME}</span>}
    </span>
  );
}
