/**
 * "Facet" piece set — original artwork drawn for this project (no third-party piece art).
 * Built from simple geometric primitives in a 45×45 viewBox so pieces stay crisp at any size.
 * Released with the project; see the About page for credits.
 */
import { memo } from "react";
import type { PieceColor, PieceType } from "./boardLogic";

interface Palette {
  fill: string;
  stroke: string;
  detail: string;
}

const PALETTES: Record<PieceColor, Palette> = {
  w: { fill: "#fbfbf8", stroke: "#1d1e20", detail: "#1d1e20" },
  b: { fill: "#2c2d31", stroke: "#0c0c0d", detail: "#d9d9d4" },
};

function Base({ x = 11.5, w = 22, y = 35.5 }: { x?: number; w?: number; y?: number }) {
  return <rect x={x} y={y} width={w} height={4.2} rx={1.6} />;
}

function Pawn() {
  return (
    <>
      <path d="M16.6 35.5c0-5.6 2.3-9.3 4.6-11.4h2.6c2.3 2.1 4.6 5.8 4.6 11.4z" />
      <rect x={18.4} y={21.6} width={8.2} height={2.9} rx={1.3} />
      <circle cx={22.5} cy={16.4} r={4.9} />
      <Base x={13} w={19} />
    </>
  );
}

function Rook({ d }: { d: string }) {
  return (
    <>
      <path d="M15.2 33.2 16.3 19h12.4l1.1 14.2z" />
      <path d="M13 10h4v3h3.2v-3h4.6v3H28v-3h4v6.6L29 19.6H16l-3-3z" />
      <rect x={12.8} y={31.5} width={19.4} height={4} rx={1.2} />
      <Base x={11} w={23} />
      <path d="M16.4 19.6h12.2" stroke={d} strokeWidth={1.2} fill="none" />
    </>
  );
}

function Knight({ d }: { d: string }) {
  return (
    <>
      <path d="M32.5 35.5c1-8.6.6-18.2-6-23.8L25.7 7.4l-3.1 2.7-3.2-3-1 4.6c-3.5 2.6-6 6-8 10-.7 1.5.3 3.2 2 3.1 2-.3 3.5-1.4 5.7-2 1.4-.4 2.6 0 3 1.1-3.2 3.4-6.7 6.4-7.1 11.6z" />
      <Base x={12} w={22.5} />
      <circle cx={18.7} cy={15.3} r={1.15} fill={d} stroke="none" />
      <circle cx={12.4} cy={22.5} r={0.65} fill={d} stroke="none" />
      <path d="M27.3 13.4c2.9 5 3.5 12.3 2.4 19.6" stroke={d} strokeWidth={1.2} fill="none" />
    </>
  );
}

function Bishop({ d }: { d: string }) {
  return (
    <>
      <path d="M18.3 30.3c-.8 2.5-2.9 4.4-5.1 5.2h18.6c-2.2-.8-4.3-2.7-5.1-5.2z" />
      <rect x={16.8} y={27.4} width={11.4} height={3} rx={1.2} />
      <path d="M22.5 10.6c-5.6 4.3-7.4 9-6.4 13.4.4 1.6 1.5 3 2.5 3.6h7.8c1-.6 2.1-2 2.5-3.6 1-4.4-.8-9.1-6.4-13.4z" />
      <circle cx={22.5} cy={8.6} r={2.2} />
      <path d="M24.9 15.6l-3.6 5.2M20.4 18.6h4.2" stroke={d} strokeWidth={1.2} fill="none" />
      <Base x={11.5} w={22} />
    </>
  );
}

function Queen({ d }: { d: string }) {
  return (
    <>
      <path d="M11.4 31.4 9.2 15.4l4.6 9.4 2.2-12.2 3.8 11.6 2.7-12.4 2.7 12.4 3.8-11.6 2.2 12.2 4.6-9.4-2.2 16z" />
      <circle cx={9.2} cy={13.4} r={2.1} />
      <circle cx={16} cy={10.6} r={2.1} />
      <circle cx={22.5} cy={9.2} r={2.1} />
      <circle cx={29} cy={10.6} r={2.1} />
      <circle cx={35.8} cy={13.4} r={2.1} />
      <rect x={11} y={31.2} width={23} height={4} rx={1.3} />
      <path d="M12.6 27.6c6.4-1.4 13.4-1.4 19.8 0" stroke={d} strokeWidth={1.2} fill="none" />
      <Base x={10.5} w={24} />
    </>
  );
}

function King({ d }: { d: string }) {
  return (
    <>
      <path d="M22.5 4.8v6.4M19.6 7.6h5.8" strokeWidth={1.7} fill="none" />
      <path d="M22.5 23.6c1.1-2.2 2.2-4.1 2.6-5.6.7-2.4 0-5-2.6-5s-3.3 2.6-2.6 5c.4 1.5 1.5 3.4 2.6 5.6z" />
      <path d="M12.2 31c-3.1-4.1-2.6-10 2.5-11.2 3.6-.8 6.4 1.8 7.8 5.2 1.4-3.4 4.2-6 7.8-5.2 5.1 1.2 5.6 7.1 2.5 11.2z" />
      <rect x={11.5} y={30.8} width={22} height={4} rx={1.3} />
      <path d="M22.5 25.2v5.4" stroke={d} strokeWidth={1.2} fill="none" />
      <Base x={10.5} w={24} />
    </>
  );
}

export const PieceSvg = memo(function PieceSvg({ color, type }: { color: PieceColor; type: PieceType }) {
  const pal = PALETTES[color];
  const d = pal.detail;
  return (
    <svg
      viewBox="0 0 45 45"
      className="piece-svg"
      aria-hidden="true"
      focusable="false"
      fill={pal.fill}
      stroke={pal.stroke}
      strokeWidth={1.5}
      strokeLinejoin="round"
      strokeLinecap="round"
    >
      {type === "p" && <Pawn />}
      {type === "r" && <Rook d={d} />}
      {type === "n" && <Knight d={d} />}
      {type === "b" && <Bishop d={d} />}
      {type === "q" && <Queen d={d} />}
      {type === "k" && <King d={d} />}
    </svg>
  );
});
