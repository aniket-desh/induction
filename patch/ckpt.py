"""Checkpoint source for the patching and lag runners: a Hub repo (branch `step{N}`) or a local root of HF folders.

    source = "EleutherAI/pythia-70m"                       -> revision step{N} from the Hub, commit hash recorded
    source = "/workspace-global/induction-dense/runs/r0"   -> <source>/step{N}/ (save_pretrained format), path and
                                                              SHA-256 of the weight files recorded instead

A thin wrapper over the shared `pythia.run.fetch`; the weights go into `pythia.model.Pythia`, so a local replica is
measured by exactly the same forward pass as a released checkpoint.
"""
from __future__ import annotations

import os

from pythia.run import fetch as _fetch


def is_local(source: str) -> bool:
    return os.path.isdir(source)


def local_steps(source: str) -> list[int]:
    return sorted(int(d[4:]) for d in os.listdir(source) if d.startswith("step") and d[4:].isdigit())


def fetch(source: str, step: int):
    """(CPU state dict, config, info dict) for checkpoint `step` of `source`."""
    local = is_local(source)
    sd, cfg, prov = _fetch(source, step, ckpt_root=source if local else None)
    return sd, cfg, dict(model=source, revision=f"step{step}", step=step, **prov)
