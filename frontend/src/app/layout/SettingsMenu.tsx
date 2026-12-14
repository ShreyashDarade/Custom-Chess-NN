import { Monitor, Moon, Settings2, Sun } from "lucide-react";
import { Popover, Segmented, Switch, cx } from "@/components/ui";
import { BOARD_THEMES, useSettings, type ThemePref } from "../settings";

export function SettingsMenu() {
  const s = useSettings();
  return (
    <Popover triggerLabel="Display settings" triggerClassName="icon-btn icon-btn--ghost" trigger={<Settings2 size={17} />}>
      <div className="settings-pop stack stack--sm">
        <p className="section-label">Theme</p>
        <Segmented<ThemePref>
          label="Theme"
          value={s.theme}
          onChange={s.setTheme}
          block
          size="sm"
          options={[
            { value: "system", label: <><Monitor size={13} /> System</> },
            { value: "light", label: <><Sun size={13} /> Light</> },
            { value: "dark", label: <><Moon size={13} /> Dark</> },
          ]}
        />
        <p className="section-label" style={{ marginTop: 8 }}>
          Board
        </p>
        <div className="board-swatches" role="radiogroup" aria-label="Board theme">
          {BOARD_THEMES.map((b) => (
            <button
              key={b.id}
              type="button"
              role="radio"
              aria-checked={s.boardTheme === b.id}
              className={cx("board-swatch", s.boardTheme === b.id && "is-active")}
              onClick={() => s.setBoardTheme(b.id)}
            >
              <span className="board-swatch__img" aria-hidden="true">
                <span style={{ background: b.light }} />
                <span style={{ background: b.dark }} />
                <span style={{ background: b.dark }} />
                <span style={{ background: b.light }} />
              </span>
              <span className="board-swatch__label">{b.label}</span>
            </button>
          ))}
        </div>
        <div style={{ marginTop: 8 }}>
          <Switch checked={s.showCoords} onChange={s.setShowCoords} label="Board coordinates" />
        </div>
      </div>
    </Popover>
  );
}
