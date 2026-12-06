"""Torch-free helpers shared by the GPU runner and the coordinator-side analysis and plotting."""
from __future__ import annotations

import os

import numpy as np

STATS = ["pr", "erank", "totvar", "top1", "top5", "top10"]


def site_names(L: int) -> list[str]:
    """The fixed spectral/activation sites of the plan, in storage order (see model.py for the hook mapping)."""
    return ["resid_pre_0"] + [f"resid_post_{l}" for l in range(L)] + ["ln_final"]


def checkpoint_steps() -> list[int]:
    """The 154 Pythia checkpoint steps: 0, 1, 2, 4, ..., 512, then 1000, 2000, ..., 143000."""
    return [0] + [2**i for i in range(10)] + list(range(1000, 143001, 1000))


def claim_next(out: str, order: list[int]):
    """Claim the first step in `order` that has neither DONE nor CLAIM under out/step<N>/, and return it (None when
    nothing is left). The claim is an O_CREAT|O_EXCL file create, so processes sharing `out` never take the same
    step and each takes the next free one as it finishes the last: a slow GPU just does fewer steps. A process that
    dies leaves its CLAIM behind, so the launcher (run_shards.sh) deletes every CLAIM before each pass."""
    for s in order:
        d = f"{out}/step{s}"
        if os.path.exists(f"{d}/DONE"):
            continue
        os.makedirs(d, exist_ok=True)
        try:
            os.close(os.open(f"{d}/CLAIM", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return s
        except FileExistsError:
            continue
    return None


def jackknife(theta_full: np.ndarray, theta_jack: np.ndarray) -> dict:
    """theta_jack (K, ...) delete-one-block replicates -> estimate, SE, 95% normal interval, bias-corrected estimate.

    SE^2 = (K-1)/K sum_b (theta_(b) - mean theta_(.))^2.
    """
    K = theta_jack.shape[0]
    m = theta_jack.mean(0)
    se = np.sqrt((K - 1) / K * ((theta_jack - m) ** 2).sum(0))
    return {"est": theta_full, "se": se, "lo": theta_full - 1.96 * se, "hi": theta_full + 1.96 * se,
            "bc": K * theta_full - (K - 1) * m}


def moment_estimators_meanfree(H: np.ndarray) -> tuple[float, float]:
    """Unbiased tr C and tr C^2 from disjoint quadruples of independent rows (copied from
    /workspace/participation-ratios/prt/spectra.py): tr C = E||h1-h2||^2/2, tr C^2 = E[((h1-h2).(h3-h4))^2]/4."""
    n = (len(H) // 4) * 4
    h1, h2, h3, h4 = (H[i:n:4] for i in range(4))
    D12, D34 = h1 - h2, h3 - h4
    t1 = 0.25 * (np.sum(D12**2, 1).mean() + np.sum(D34**2, 1).mean())
    t2 = 0.25 * np.mean(np.sum(D12 * D34, 1) ** 2)
    return float(t1), float(t2)


def weights_sha256(path: str) -> dict:
    """SHA-256 of each weight file (*.safetensors, *.bin) in a checkpoint folder."""
    import hashlib
    import os

    out = {}
    for f in sorted(os.listdir(path)):
        if f.endswith((".safetensors", ".bin")):
            h = hashlib.sha256()
            with open(os.path.join(path, f), "rb") as fh:
                for b in iter(lambda: fh.read(1 << 24), b""):
                    h.update(b)
            out[f] = h.hexdigest()
    return out
