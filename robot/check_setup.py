#!/usr/bin/env python3
"""Check local CT2 dependencies and approved model files without an API key."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import ct2_core
from checkpoint_registry import select_checkpoint
from model_assets import verify_layout


def check_setup(root, *, load_model=False, device="cpu"):
    root = Path(root).expanduser().resolve()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false")
    torch, transformers = ct2_core.load_inference_dependencies()
    # Transformers is lazy: importing the package alone does not establish
    # that CT2's actual backbone can be imported.
    from transformers import ModernBertConfig, ModernBertForMaskedLM
    verified = verify_layout(root)
    checkpoint, spec = select_checkpoint(root)
    result = {"python": sys.executable, "torch": torch.__version__,
              "transformers": transformers.__version__, "modernbert_import": True,
              "model_root": str(root), "checkpoint": str(checkpoint),
              "checkpoint_update": spec["update"], "verified_files": len(verified),
              "checkpoint_sha256": spec["sha256"], "model_loaded": False}
    if load_model:
        adapter = ct2_core.CT2Adapter(root, device=device)
        result.update(model_loaded=True, device=adapter.provenance["device"],
                      load_seconds=adapter.provenance["load_seconds"])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=Path(os.environ.get("CT2_STUDIO_ROOT", str(Path.home() / "ct2-robot"))))
    parser.add_argument("--load-model", action="store_true", help="Also load the real checkpoint into memory")
    parser.add_argument("--device", choices=("cpu", "auto", "cuda", "mps"), default="cpu")
    args = parser.parse_args(argv)
    print("Checking Python imports and checkpoint/asset checksums...", flush=True)
    try:
        result = check_setup(args.root, load_model=args.load_model, device=args.device)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, "CT2 setup check failed: " + str(exc) + "\n")
    print(json.dumps(result, indent=2))
    print("CT2 setup checks passed. API access is tested separately with Test & connect.")


if __name__ == "__main__":
    main()
