import { useMemo, useState } from "react";
import type { CheckpointRecord, MutationEvent } from "@/api/types";
import { Badge, Button, EmptyState, Panel, Select } from "@/components/ui";
import { fmtDateTime, fmtDec, fmtInt, humanize, shortId } from "@/lib/format";

export function CheckpointsTable({ checkpoints, onSelect }: { checkpoints: CheckpointRecord[]; onSelect: (id: string) => void }) {
  const rows = [...checkpoints].sort((a, b) => b.created_at_ms - a.created_at_ms);
  return (
    <Panel title="Checkpoints" subtitle={`${rows.length} saved · runs resume from the latest run_state`} flush>
      {rows.length === 0 ? (
        <EmptyState compact title="No checkpoints yet" />
      ) : (
        <div className="table-wrap tr-scrolltable">
          <table className="table table--compact">
            <caption className="sr-only">Checkpoint history</caption>
            <thead>
              <tr>
                <th scope="col">Saved</th>
                <th scope="col">Kind</th>
                <th scope="col">Member</th>
                <th scope="col" className="r">
                  Gen
                </th>
                <th scope="col" className="r">
                  Elo
                </th>
                <th scope="col">Path</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((c) => (
                <tr key={c.checkpoint_id || `${c.path}${c.created_at_ms}`}>
                  <td className="faint">{fmtDateTime(c.created_at_ms)}</td>
                  <td>
                    <Badge tone={c.kind === "champion" ? "brass" : c.kind === "run_state" ? "accent" : "neutral"}>{humanize(c.kind)}</Badge>
                  </td>
                  <td>
                    {c.member_id ? (
                      <button type="button" className="tr-linkbtn mono" onClick={() => onSelect(c.member_id)}>
                        {shortId(c.member_id, 12)}
                      </button>
                    ) : (
                      "—"
                    )}
                  </td>
                  <td className="r">{c.generation}</td>
                  <td className="r">{c.elo ? fmtInt(c.elo) : "—"}</td>
                  <td className="mono faint tr-path" title={c.path}>
                    {c.path || "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
}

const PAGE = 60;

export function MutationLog({ mutations, onSelect }: { mutations: MutationEvent[]; onSelect: (id: string) => void }) {
  const [kind, setKind] = useState("all");
  const [limit, setLimit] = useState(PAGE);
  const kinds = useMemo(() => [...new Set(mutations.map((m) => m.kind))].sort(), [mutations]);
  const rows = useMemo(
    () => [...mutations].filter((m) => kind === "all" || m.kind === kind).sort((a, b) => b.generation - a.generation),
    [mutations, kind],
  );
  return (
    <Panel
      title="Mutation log"
      subtitle={`${rows.length} event${rows.length === 1 ? "" : "s"}`}
      flush
      actions={
        <Select
          aria-label="Filter by mutation kind"
          value={kind}
          onChange={(e) => {
            setKind(e.target.value);
            setLimit(PAGE);
          }}
          style={{ height: 28, width: 170 }}
        >
          <option value="all">All kinds</option>
          {kinds.map((k) => (
            <option key={k} value={k}>
              {humanize(k)}
            </option>
          ))}
        </Select>
      }
    >
      {rows.length === 0 ? (
        <EmptyState compact title="No mutations recorded" />
      ) : (
        <>
          <div className="table-wrap tr-scrolltable">
            <table className="table table--compact">
              <caption className="sr-only">Mutation log</caption>
              <thead>
                <tr>
                  <th scope="col" className="r">
                    Gen
                  </th>
                  <th scope="col">Child</th>
                  <th scope="col">Parent</th>
                  <th scope="col">Kind</th>
                  <th scope="col">Detail</th>
                  <th scope="col" className="r">
                    Magnitude
                  </th>
                </tr>
              </thead>
              <tbody>
                {rows.slice(0, limit).map((m, i) => (
                  <tr key={`${m.member_id}-${m.kind}-${i}`}>
                    <td className="r">{m.generation}</td>
                    <td>
                      <button type="button" className="tr-linkbtn mono" onClick={() => onSelect(m.member_id)}>
                        {shortId(m.member_id, 10)}
                      </button>
                    </td>
                    <td>
                      {m.parent_id ? (
                        <button type="button" className="tr-linkbtn mono" onClick={() => onSelect(m.parent_id)}>
                          {shortId(m.parent_id, 10)}
                        </button>
                      ) : (
                        "—"
                      )}
                    </td>
                    <td>
                      <Badge>{humanize(m.kind)}</Badge>
                    </td>
                    <td className="tr-detailcell" title={m.detail}>
                      {m.detail || "—"}
                    </td>
                    <td className="r">{m.magnitude ? fmtDec(m.magnitude, 3) : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {rows.length > limit && (
            <div className="tr-more">
              <Button size="sm" variant="ghost" onClick={() => setLimit((l) => l + PAGE)}>
                Show {Math.min(PAGE, rows.length - limit)} more
              </Button>
            </div>
          )}
        </>
      )}
    </Panel>
  );
}
