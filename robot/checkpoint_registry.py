"""Pinned CT2 checkpoint identities supported by this application release."""
from pathlib import Path


DEFAULT_UPDATE = 273192
CHECKPOINTS = {
    273192: {
        "update": 273192,
        "filename": "update_000273192.ckpt",
        "sha256": "2181e8b94eb9f969d38377855244375684415b516ce936bc1f34adf859b7673a",
    },
    222395: {
        "update": 222395,
        "filename": "update_000222395.ckpt",
        "sha256": "6d3b8034533d7c8d2429a23ab10bec954d3b9b896dd86f809e1ce53e0fb2662b",
    },
}


def select_checkpoint(root):
    """Return the preferred present checkpoint path and a copy of its spec.

    Presence does not imply validity. A corrupt or invalid preferred checkpoint
    must fail verification rather than silently selecting legacy weights.
    """
    directory = Path(root).expanduser().resolve() / "checkpoints"
    order = [DEFAULT_UPDATE] + [update for update in CHECKPOINTS if update != DEFAULT_UPDATE]
    for update in order:
        spec = CHECKPOINTS[update]
        path = directory / spec["filename"]
        if path.exists() or path.is_symlink():
            return path, dict(spec)
    preferred = dict(CHECKPOINTS[DEFAULT_UPDATE])
    return directory / preferred["filename"], preferred
