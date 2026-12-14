import { useRef, useState, type ChangeEvent, type FormEvent } from "react";
import { Link, useNavigate } from "react-router";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { FileUp, Import } from "lucide-react";
import { gamesApi } from "@/api/endpoints";
import { errorMessage } from "@/api/client";
import { qk } from "@/api/queryKeys";
import type { GameState } from "@/api/types";
import { usePlayer } from "@/app/player";
import { Button, Field, Panel, Switch, Textarea, useToast } from "@/components/ui";
import { resultHeadline, sideLabel } from "@/lib/gameText";

const MAX_BYTES = 5 * 1024 * 1024;

/** Paste or upload PGN → POST /api/games/import → open the imported game(s). */
export function PgnImportPanel() {
  const { player } = usePlayer();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const toast = useToast();
  const fileRef = useRef<HTMLInputElement>(null);
  const [pgn, setPgn] = useState("");
  const [fileName, setFileName] = useState<string | null>(null);
  const [attach, setAttach] = useState(true);
  const [imported, setImported] = useState<GameState[] | null>(null);

  const mutation = useMutation({
    mutationFn: () => gamesApi.importPgn({ pgn, player_id: attach && player ? player.id : undefined }),
    meta: { silent: true },
    onSuccess: (games) => {
      qc.invalidateQueries({ queryKey: qk.gamesAll });
      games.forEach((g) => qc.setQueryData(qk.game(g.id), g));
      if (games.length === 1) {
        navigate(`/analysis/${games[0].id}`);
        return;
      }
      setImported(games);
      toast.success(`Imported ${games.length} games`);
    },
  });

  const onFile = async (e: ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    if (f.size > MAX_BYTES) {
      toast.error("File too large", "PGN files up to 5 MB are supported.");
      return;
    }
    setPgn(await f.text());
    setFileName(f.name);
  };

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (pgn.trim()) mutation.mutate();
  };

  return (
    <div className="an-import">
      <Panel title="Import PGN" subtitle="Paste one or more games, or upload a .pgn file. Imported games open in analysis.">
        <form className="stack" onSubmit={submit}>
          <Field label="PGN" htmlFor="an-pgn" hint={fileName ? `Loaded ${fileName}` : undefined} error={mutation.isError ? errorMessage(mutation.error) : undefined}>
            <Textarea
              id="an-pgn"
              className="mono an-pgn"
              rows={12}
              value={pgn}
              onChange={(e) => {
                setPgn(e.target.value);
                setFileName(null);
              }}
              placeholder={'[Event "Casual game"]\n[White "Alice"]\n[Black "Bob"]\n\n1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 *'}
              spellCheck={false}
            />
          </Field>
          <div className="row row--wrap row--between">
            <div className="row">
              <input ref={fileRef} type="file" accept=".pgn,text/plain,application/x-chess-pgn" className="sr-only" id="an-pgn-file" onChange={onFile} tabIndex={-1} />
              <Button icon={<FileUp size={15} />} onClick={() => fileRef.current?.click()}>
                Upload file
              </Button>
              {player && <Switch checked={attach} onChange={setAttach} label={`Link to ${player.name}`} />}
            </div>
            <Button type="submit" variant="primary" icon={<Import size={15} />} loading={mutation.isPending} disabled={!pgn.trim()}>
              Import
            </Button>
          </div>
        </form>
      </Panel>

      {imported && (
        <Panel title={`Imported ${imported.length} games`} flush>
          {imported.length === 0 ? (
            <p className="an-unavail">No games were found in that PGN.</p>
          ) : (
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr>
                    <th scope="col">Players</th>
                    <th scope="col">Result</th>
                    <th scope="col" className="r">
                      Moves
                    </th>
                    <th scope="col">
                      <span className="sr-only">Actions</span>
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {imported.map((g) => (
                    <tr key={g.id}>
                      <td>
                        {sideLabel(g.white)} <span className="faint">vs</span> {sideLabel(g.black)}
                        {g.opening && <div className="faint an-small">{g.opening.name}</div>}
                      </td>
                      <td title={resultHeadline(g.result, g.termination, g.status)}>{g.result}</td>
                      <td className="r">{Math.ceil(g.moves.length / 2)}</td>
                      <td className="r">
                        <div className="row" style={{ justifyContent: "flex-end" }}>
                          <Link to={`/games/${g.id}`}>Open</Link>
                          <Link to={`/analysis/${g.id}`}>Analyse</Link>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      )}
    </div>
  );
}
