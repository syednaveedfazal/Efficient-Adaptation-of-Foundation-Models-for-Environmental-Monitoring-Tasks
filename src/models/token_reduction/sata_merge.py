"""
src/models/token_reduction/sata_merge.py — SATA-Merge: structure-aware token merging.

A spatial-autocorrelation score picks uniform tokens, they are merged 4:1, the transformer blocks run
on the reduced set (attention and FFN), and the full grid is rebuilt by delta-residual unmerging.

The merging operations are the Exp 1B ones, imported unchanged from src/models/sata_topolora.py:
`compute_morans_i`, `build_sata_routing`, `merge_tokens_mlerp`, `unmerge_tokens`. With the default
arguments this class computes exactly what Exp 1B Step 2 computes (tests/test_sata_merge.py, test 2).

Two properties of that code differ from how it is sometimes described:
  * `compute_morans_i` uses the cosine similarity of the raw token features to their grid neighbours;
    it does not subtract the image's mean token first. `center=True` adds that step.
  * in `token` mode a merged token joins the most similar anchor (cosine similarity) anywhere in the
    image, so groups are not forced to be spatially contiguous and their sizes vary around 4.
    `window` mode merges fixed 2x2 windows, which are contiguous by construction.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn.functional as F

from src.models.sata_topolora import (
    _get_nbr_inv, build_sata_routing, compute_morans_i, merge_tokens_mean, merge_tokens_mlerp, unmerge_tokens,
)
from src.models.token_reduction.base import TokenReducer

# Exp 1B keeps 448 of 1,024 patch tokens (449 of 1,025 with CLS); quoted as "0.44" in the plan.
EXP1B_KEEP_RATIO = 448 / 1024
GROUP = 4  # tokens per merged group (4:1)

MODES = ("token", "window")
SCORERS = ("moran", "random", "geary")

_WIN_CACHE: Dict[tuple, torch.Tensor] = {}


def local_gearys_c(h: torch.Tensor, grid_hw: Tuple[int, int]) -> torch.Tensor:
    """(B, N) local Geary's C: mean squared feature difference to the (up to) 8 neighbours. Low = uniform."""
    B, N, D = h.shape
    H, W = grid_hw
    x = h.float().transpose(1, 2).reshape(B, D, H, W)
    inv = _get_nbr_inv(H, W, x.device, x.dtype)

    def nbr_mean(t):
        return (F.avg_pool2d(t, 3, stride=1, padding=1, divisor_override=1) - t) * inv

    sq = (x * x).sum(dim=1, keepdim=True)
    c = sq + nbr_mean(sq) - 2.0 * (x * nbr_mean(x)).sum(dim=1, keepdim=True)
    return c.reshape(B, N) / D


def _window_index(H: int, W: int, device: torch.device) -> torch.Tensor:
    """(H*W,) id of the 2x2 window each raster-ordered token belongs to."""
    key = (H, W, device)
    if key not in _WIN_CACHE:
        rows = torch.arange(H, device=device) // 2
        cols = torch.arange(W, device=device) // 2
        _WIN_CACHE[key] = (rows[:, None] * (W // 2) + cols[None, :]).reshape(-1)
    return _WIN_CACHE[key]


def window_scores(s: torch.Tensor, grid_hw: Tuple[int, int]) -> torch.Tensor:
    """(B, N) token scores -> (B, N/4) window scores: the minimum over each 2x2 window."""
    B, N = s.shape
    H, W = grid_hw
    if H % 2 or W % 2:
        raise ValueError(f"window mode needs an even grid, got {H}x{W}")
    return s.view(B, H // 2, 2, W // 2, 2).permute(0, 1, 3, 2, 4).reshape(B, N // GROUP, GROUP).amin(dim=-1)


def build_window_routing(s: torch.Tensor, grid_hw: Tuple[int, int], n_merge: int):
    """
    Merge the `n_merge` highest-scoring 2x2 windows into one token each; keep every other token.
    Same return format as `build_sata_routing(..., return_counts=True)`: index 0 is CLS, then the
    kept tokens in raster order, then one bucket per merged window.
    """
    B, N = s.shape
    H, W = grid_hw
    n_keep = N - GROUP * n_merge
    with torch.no_grad():
        top = window_scores(s, grid_hw).topk(n_merge, dim=1, sorted=False).indices
        merged = torch.zeros((B, N // GROUP), device=s.device, dtype=torch.bool).scatter_(1, top, True)
        win_of = _window_index(H, W, s.device)
        tok_merged = merged[:, win_of]
        tok_bucket = (merged.long().cumsum(dim=1) + n_keep)[:, win_of]   # n_keep + 1 .. n_keep + n_merge
        keep_bucket = (~tok_merged).long().cumsum(dim=1)                 # 1 .. n_keep
        dst = torch.zeros((B, 1 + N), device=s.device, dtype=torch.long)
        dst[:, 1:] = torch.where(tok_merged, tok_bucket, keep_bucket)
        n_small = 1 + n_keep + n_merge
        counts = torch.ones((B, n_small), device=s.device, dtype=torch.float32)
        counts[:, 1 + n_keep:] = float(GROUP)
        inv = (1.0 / counts).unsqueeze(-1)
    return dst, inv, counts, n_small


class SataMerge(TokenReducer):
    refresh = True
    min_keep_ratio = 1.0 / GROUP  # every token in a 4:1 group

    def __init__(
        self,
        keep_ratio: float = EXP1B_KEEP_RATIO,
        blocks: Sequence[int] = (8, 12, 16, 20),
        mode: str = "token",
        scorer: str = "moran",
        center: bool = False,
        merge_op: str = "mlerp",
        unmerge: str = "delta",
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if scorer not in SCORERS:
            raise ValueError(f"scorer must be one of {SCORERS}, got {scorer!r}")
        if merge_op not in ("mlerp", "mean"):
            raise ValueError(f"merge_op must be 'mlerp' or 'mean', got {merge_op!r}")
        super().__init__(keep_ratio=keep_ratio, blocks=blocks)
        self.mode = mode
        self.scorer = scorer
        self.center = bool(center)
        self.merge_op = merge_op
        self.unmerge = unmerge

    def plan(self, n: int) -> Tuple[int, int]:
        """(merged groups, unmerged tokens) for n patch tokens; kept = groups + unmerged ≈ keep_ratio * n."""
        target = round(self.keep_ratio * n)
        groups = min(n // GROUP, max(0, round((n - target) / (GROUP - 1))))
        return groups, n - GROUP * groups

    @torch.no_grad()
    def score(self, tokens: torch.Tensor, grid_hw: Tuple[int, int]) -> torch.Tensor:
        """(B, N) score of the patch tokens; the highest scores are merged first."""
        t = tokens.detach()
        if self.scorer == "random":
            return torch.rand(t.shape[:2], device=t.device)
        if self.scorer == "geary":
            return -local_gearys_c(t, grid_hw)
        if self.center:
            t = t - t.mean(dim=1, keepdim=True)
        return compute_morans_i(t, grid_size=grid_hw)

    @torch.no_grad()
    def route(self, x: torch.Tensor, s: torch.Tensor, grid_hw: Tuple[int, int], block_idx: int):
        """(destination index, inverse counts, counts, reduced length) for the given scores."""
        groups, n_keep = self.plan(s.shape[1])
        if self.mode == "window":
            return build_window_routing(s, grid_hw, groups)
        # Only the choice of tokens differs between scorers; grouping is always by cosine similarity.
        feats = self.encoder.blocks[block_idx].norm1(x)[:, self.num_prefix:, :]
        return build_sata_routing(h_spatial=feats, s=s, keep_B=n_keep, merge_ratio=GROUP, return_counts=True)

    def reduce(self, x: torch.Tensor, grid_hw: Tuple[int, int], block_idx: int) -> Tuple[torch.Tensor, Any]:
        n = x.shape[1] - self.num_prefix
        if n != grid_hw[0] * grid_hw[1]:
            raise ValueError(f"SATA-Merge needs the full {grid_hw} grid, got {n} patch tokens")
        if self.plan(n)[0] == 0:
            return x, None
        s = self.score(x[:, self.num_prefix:, :], grid_hw)
        dst, inv, counts, n_small = self.route(x, s, grid_hw, block_idx)
        if self.merge_op == "mlerp":
            x_small = merge_tokens_mlerp(x, dst, inv, counts, n_small)
        else:
            x_small = merge_tokens_mean(x, dst, inv, n_small)
        return x_small, {"x_in": x, "x_small_in": x_small, "dst": dst, "counts": counts}

    def restore(self, x_small: torch.Tensor, state: Any) -> torch.Tensor:
        if state is None:
            return x_small
        return unmerge_tokens(x_small, state["dst"], x_span_in=state["x_in"],
                              x_reduced_in=state["x_small_in"], unmerge_mode=self.unmerge)

    def extra_repr(self) -> str:
        return (f"mode={self.mode}, scorer={self.scorer}, keep_ratio={self.keep_ratio:.4f}, "
                f"blocks={self.blocks}, center={self.center}, merge_op={self.merge_op}, unmerge={self.unmerge}")
