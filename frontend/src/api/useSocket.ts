import { useEffect, useRef, useState } from "react";
import { ReconnectingSocket, type SocketStatus } from "./ws";

/**
 * Subscribe to a server WebSocket for the lifetime of the component (or while `path` is non-null).
 * The latest `onMessage` is always used without reconnecting.
 */
export function useSocket<M extends { type: string }>(
  path: string | null,
  onMessage: (msg: M) => void,
): SocketStatus {
  const [status, setStatus] = useState<SocketStatus>("closed");
  const handler = useRef(onMessage);
  useEffect(() => {
    handler.current = onMessage;
  });

  useEffect(() => {
    if (!path) return;
    const sock = new ReconnectingSocket<M>({
      path,
      onMessage: (m) => handler.current(m),
      onStatus: setStatus,
    });
    sock.start();
    return () => sock.stop();
  }, [path]);

  return path ? status : "closed";
}
