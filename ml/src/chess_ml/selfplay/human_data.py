"""Human position datasets used by Track B (read-only views of the Track A npz shards).

Data hygiene (enforced by construction, see docs/EVOLUTION.md):
  * `train.npz` -> supervised human loss inside the evolution trainer (`HumanTrainSet`).
  * `val.npz`   -> a FIXED, seeded subset scores human-likeness fitness (`HumanEvalSet`).
  * `test.npz`  -> never opened by evolution; only `evolution.report` reads it for final reporting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chess
import numpy as np

from chess_ml.selfplay.moves import legal_indices

KEYS = ("boards", "contexts", "style_targets", "policy_targets", "value_targets")


def _npz_memmap(path: Path) -> dict[str, np.ndarray] | None:
    """Memory-map the arrays of an UNCOMPRESSED .npz (np.savez) without reading it into RAM.

    Worker processes then share the OS page cache instead of each holding a private copy of the
    ~300 MB board tensor. Returns None for compressed archives (callers fall back to np.load)."""
    import zipfile

    out: dict[str, np.ndarray] = {}
    try:
        with zipfile.ZipFile(path) as zf, open(path, "rb") as fh:
            for info in zf.infolist():
                if not info.filename.endswith(".npy"):
                    continue
                if info.compress_type != zipfile.ZIP_STORED:
                    return None
                fh.seek(info.header_offset)
                local = fh.read(30)
                name_len = int.from_bytes(local[26:28], "little")
                extra_len = int.from_bytes(local[28:30], "little")
                fh.seek(info.header_offset + 30 + name_len + extra_len)
                version = np.lib.format.read_magic(fh)
                shape, fortran, dtype = np.lib.format._read_array_header(fh, version)  # noqa: SLF001
                if dtype.hasobject or fortran:
                    return None
                out[info.filename[:-4]] = np.memmap(path, dtype=dtype, mode="r", offset=fh.tell(), shape=shape)
    except (OSError, ValueError, zipfile.BadZipFile):
        return None
    return out


def _load(path: Path, max_positions: int | None, seed: int) -> dict[str, np.ndarray]:
    arrays = _npz_memmap(path)
    z = arrays if arrays is not None else np.load(path)
    try:
        n = int(z["policy_targets"].shape[0])
        idx = None
        if max_positions and max_positions < n:
            idx = np.sort(np.random.default_rng(seed).choice(n, size=max_positions, replace=False))
        out = {}
        for k in KEYS:
            a = z[k]
            if idx is not None:
                out[k] = np.asarray(a[idx])
            elif arrays is not None and k == "boards":
                out[k] = a  # keep the big tensor memory-mapped; rows are gathered per batch
            else:
                out[k] = np.asarray(a)
    finally:
        if arrays is None:
            z.close()
    if not isinstance(out["boards"], np.memmap):
        out["boards"] = np.ascontiguousarray(out["boards"], dtype=np.float32)
    out["contexts"] = np.ascontiguousarray(out["contexts"], dtype=np.float32)
    for k in ("style_targets", "policy_targets", "value_targets"):
        out[k] = out[k].astype(np.int64)
    return out


@dataclass
class HumanTrainSet:
    boards: np.ndarray
    contexts: np.ndarray
    styles: np.ndarray
    policy: np.ndarray
    value: np.ndarray

    @classmethod
    def load(cls, path: str | Path, max_positions: int | None = None, seed: int = 0) -> "HumanTrainSet":
        d = _load(Path(path), max_positions, seed)
        return cls(d["boards"], d["contexts"], d["style_targets"], d["policy_targets"], d["value_targets"])

    def __len__(self) -> int:
        return int(self.policy.shape[0])

    def sample(self, rng: np.random.Generator, n: int) -> tuple[np.ndarray, ...]:
        idx = np.sort(rng.integers(0, len(self), size=n))
        boards = np.ascontiguousarray(self.boards[idx], dtype=np.float32)
        return boards, self.contexts[idx], self.styles[idx], self.policy[idx], self.value[idx]


def board_from_planes(planes: np.ndarray) -> chess.Board:
    """Rebuild a position from its side-to-move oriented planes.

    The planes are oriented so the side to move plays "up", which is exactly a position with White
    to move (vertical mirror + colour swap is a chess symmetry and keeps castling sides). Its legal
    moves map to the same policy indices as the original position's, so this yields exact legal
    masks for pre-encoded datasets that do not store FENs."""
    b = chess.Board(None)
    pieces = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
    for ch in range(12):
        color = chess.WHITE if ch < 6 else chess.BLACK
        pt = pieces[ch % 6]
        rs, fs = np.nonzero(planes[ch] > 0.5)
        for r, f in zip(rs.tolist(), fs.tolist()):
            b.set_piece_at(chess.square(f, r), chess.Piece(pt, color))
    b.turn = chess.WHITE
    rights = 0
    if planes[13, 0, 0] > 0.5:
        rights |= chess.BB_H1
    if planes[14, 0, 0] > 0.5:
        rights |= chess.BB_A1
    if planes[15, 0, 0] > 0.5:
        rights |= chess.BB_H8
    if planes[16, 0, 0] > 0.5:
        rights |= chess.BB_A8
    b.castling_rights = rights
    eps = np.argwhere(planes[17] > 0.5)
    b.ep_square = chess.square(int(eps[0][1]), int(eps[0][0])) if len(eps) else None
    b.halfmove_clock = int(round(float(planes[18, 0, 0]) * 100))
    return b


@dataclass
class HumanEvalSet:
    """Fixed seeded subset of a held-out split with exact legal-move index lists."""

    boards: np.ndarray
    contexts: np.ndarray
    styles: np.ndarray
    policy: np.ndarray
    legal_idx: np.ndarray   # (N, L) padded with -1

    @classmethod
    def load(cls, path: str | Path, max_positions: int = 2000, seed: int = 1234) -> "HumanEvalSet":
        d = _load(Path(path), max_positions, seed)
        keep: list[int] = []
        lists: list[np.ndarray] = []
        for i in range(d["boards"].shape[0]):
            b = board_from_planes(d["boards"][i])
            ms = list(b.legal_moves)
            if not ms:
                continue
            ix = legal_indices(b, ms)
            if int(d["policy_targets"][i]) not in set(ix.tolist()):
                continue  # target not reconstructible as legal (corrupt row); skip deterministically
            keep.append(i)
            lists.append(ix)
        width = max(len(x) for x in lists)
        legal = np.full((len(lists), width), -1, dtype=np.int64)
        for k, ix in enumerate(lists):
            legal[k, : len(ix)] = ix
        k = np.asarray(keep, dtype=np.int64)
        return cls(d["boards"][k], d["contexts"][k], d["style_targets"][k], d["policy_targets"][k], legal)

    def __len__(self) -> int:
        return int(self.policy.shape[0])
