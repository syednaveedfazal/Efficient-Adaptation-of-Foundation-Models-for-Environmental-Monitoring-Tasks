"""
src/models/token_reduction/base.py — Interface every token-reduction method implements.

The encoder loop lives in `segmentor.py` and is the same for every method. It calls

    x_small, state = reducer.reduce(x, grid_hw, block_idx)   # right before block `block_idx`
    x_full         = reducer.restore(x_small, state)         # before the decoder (and before a refresh)

at the blocks listed in `token_reduction.blocks`. See docs/TOKEN_REDUCER_API.md.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


class TokenReducer(nn.Module):
    """
    Class attributes a method may override:

        refresh         True:  the full grid is restored before every further `reduce` call, so each
                               call sees all tokens again (SATA-Merge, "Refresh-4").
                        False: reductions stack (ToMe- or ALGM-style); states are undone in reverse
                               order before the decoder.
        num_prefix      number of leading non-spatial tokens in x (1 = CLS). They must stay first.
        min_keep_ratio  smallest keep ratio the method can reach.
    """

    refresh: bool = True
    num_prefix: int = 1
    min_keep_ratio: float = 0.0

    def __init__(self, keep_ratio: float = 1.0, blocks: Sequence[int] = ()):
        super().__init__()
        self.blocks: Tuple[int, ...] = tuple(sorted({int(b) for b in blocks}))
        if any(b < 0 for b in self.blocks):
            raise ValueError(f"blocks must be >= 0, got {self.blocks}")
        self.set_keep_ratio(keep_ratio)
        self._encoder_ref: Optional[tuple] = None
        self.profiling = False
        self.reset_stats()

    # ── the three methods of the interface ───────────────────────────────────
    def reduce(self, x: torch.Tensor, grid_hw: Tuple[int, int], block_idx: int) -> Tuple[torch.Tensor, Any]:
        """
        x: (B, num_prefix + N, C) tokens entering block `block_idx`; N = H * W in raster order when
        the grid is full. Returns the reduced tokens and whatever `restore` needs. Return state None
        when nothing was reduced. If state is a dict with the key "attn_mask", the encoder passes
        that tensor to every following block until the state is restored (size-weighted attention).
        """
        raise NotImplementedError

    def restore(self, x_small: torch.Tensor, state: Any) -> torch.Tensor:
        """Undo one `reduce` call: back to the token count and order that call received."""
        raise NotImplementedError

    def stats(self) -> Dict[str, Any]:
        """Tokens entering each block in the last forward pass, and timings if profiling was on."""
        n = max(1, self._n_forward)
        full = self._full_tokens or 0
        return {
            "tokens_per_block": list(self._tokens),
            "kept_token_ratio": (sum(self._tokens) / (len(self._tokens) * full)) if self._tokens and full else None,
            "overhead_ms_per_forward": {k: 1000.0 * v / n for k, v in self._timers.items()},
            "n_forward": self._n_forward,
        }

    # ── provided by the base class ───────────────────────────────────────────
    def set_keep_ratio(self, keep_ratio: float) -> None:
        """Change the token budget (also after training; used by the keep-ratio sweeps)."""
        r = float(keep_ratio)
        if not (self.min_keep_ratio <= r <= 1.0) or r <= 0.0:
            raise ValueError(f"{type(self).__name__}: keep_ratio must be in "
                             f"[{self.min_keep_ratio}, 1.0], got {keep_ratio}")
        self.keep_ratio = r

    def bind(self, encoder: nn.Module) -> None:
        """Give the method read access to the encoder (kept out of the module tree and state dict)."""
        self._encoder_ref = (encoder,)

    @property
    def encoder(self) -> nn.Module:
        if self._encoder_ref is None:
            raise RuntimeError("TokenReducer.bind(encoder) was not called")
        return self._encoder_ref[0]

    def reset_stats(self) -> None:
        self._timers: Dict[str, float] = {}
        self._tokens: List[int] = []
        self._full_tokens: Optional[int] = None
        self._n_forward = 0

    def begin_forward(self, full_tokens: int) -> None:
        self._tokens = []
        self._full_tokens = int(full_tokens)
        self._n_forward += 1

    def note_tokens(self, n: int) -> None:
        self._tokens.append(int(n))

    @contextmanager
    def timed(self, name: str):
        """Synchronised wall-clock timer; does nothing unless `self.profiling` is True."""
        if not self.profiling:
            yield
            return
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if cuda:
                torch.cuda.synchronize()
            self._timers[name] = self._timers.get(name, 0.0) + (time.perf_counter() - t0)
