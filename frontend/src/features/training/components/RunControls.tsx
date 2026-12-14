import { useState } from "react";
import { Pause, Play, Save, Square } from "lucide-react";
import type { RunAction } from "@/api/endpoints";
import { Button, Dialog } from "@/components/ui";
import { allowedActions } from "../transforms";
import { useRunAction } from "../hooks";

/** State-aware run controls with a confirmation step for stopping. */
export function RunControls({ runId, state, disabled }: { runId: string; state: string; disabled: boolean }) {
  const action = useRunAction(runId);
  const [confirmStop, setConfirmStop] = useState(false);
  const allowed = allowedActions(state);
  const pending = action.isPending ? action.variables : null;
  const run = (a: RunAction) => action.mutate(a);
  if (allowed.length === 0) return null;
  return (
    <>
      {allowed.includes("pause") && (
        <Button icon={<Pause size={15} />} onClick={() => run("pause")} loading={pending === "pause"} disabled={disabled || action.isPending}>
          Pause
        </Button>
      )}
      {allowed.includes("resume") && (
        <Button
          variant="primary"
          icon={<Play size={15} />}
          onClick={() => run("resume")}
          loading={pending === "resume"}
          disabled={disabled || action.isPending}
          title={state === "interrupted" || state === "failed" ? "Recover from the last checkpoint" : undefined}
        >
          {state === "interrupted" || state === "failed" ? "Recover" : "Resume"}
        </Button>
      )}
      {allowed.includes("save") && (
        <Button icon={<Save size={15} />} onClick={() => run("save")} loading={pending === "save"} disabled={disabled || action.isPending}>
          Save checkpoint
        </Button>
      )}
      {allowed.includes("stop") && (
        <Button variant="danger" icon={<Square size={14} />} onClick={() => setConfirmStop(true)} loading={pending === "stop"} disabled={disabled || action.isPending}>
          Stop
        </Button>
      )}
      <Dialog
        open={confirmStop}
        onClose={() => setConfirmStop(false)}
        title="Stop this run?"
        description="The current generation finishes its phase, the full run state is checkpointed, and the run stops. You can resume it later from that checkpoint."
        size="sm"
        footer={
          <>
            <Button variant="ghost" onClick={() => setConfirmStop(false)}>
              Keep running
            </Button>
            <Button
              variant="danger"
              icon={<Square size={14} />}
              onClick={() => {
                setConfirmStop(false);
                run("stop");
              }}
            >
              Stop run
            </Button>
          </>
        }
      />
    </>
  );
}
