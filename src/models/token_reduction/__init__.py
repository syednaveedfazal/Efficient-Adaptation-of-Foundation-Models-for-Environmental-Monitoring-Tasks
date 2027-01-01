"""
Token-reduction methods, selected by the config key `token_reduction.method`.

To add a method: subclass `TokenReducer`, import it here and add one line to REDUCER_REGISTRY.
Every other key of the `token_reduction` block is passed to its constructor.
"""

from typing import Optional

from src.models.token_reduction.base import TokenReducer
from src.models.token_reduction.sata_merge import SataMerge

REDUCER_REGISTRY = {
    "sata_merge": SataMerge,
}


def build_token_reducer(cfg: Optional[dict]) -> Optional[TokenReducer]:
    """None for a missing block or method 'none'; otherwise the configured TokenReducer."""
    cfg = dict(cfg or {})
    method = cfg.pop("method", "none")
    if method in (None, "none"):
        return None
    if method not in REDUCER_REGISTRY:
        raise KeyError(f"token_reduction.method {method!r} is not registered: {['none', *REDUCER_REGISTRY]}")
    return REDUCER_REGISTRY[method](**cfg)
