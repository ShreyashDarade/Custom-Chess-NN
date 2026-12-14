import type { ReactNode } from "react";

export interface Column<T> {
  key: string;
  label: string;
  align?: "r" | "c";
  render: (row: T) => ReactNode;
}

/** Compact table used for chart "table views" and small listings. */
export function DataTable<T>({
  rows,
  columns,
  rowKey,
  caption,
}: {
  rows: readonly T[];
  columns: Column<T>[];
  rowKey: (row: T, i: number) => string;
  caption: string;
}) {
  return (
    <div className="table-wrap">
      <table className="table table--compact">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr>
            {columns.map((c) => (
              <th key={c.key} scope="col" className={c.align}>
                {c.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={rowKey(r, i)}>
              {columns.map((c) => (
                <td key={c.key} className={c.align}>
                  {c.render(r)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
