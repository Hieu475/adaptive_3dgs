"""Per-GPU calibration profile and GPU-independent choice of (K, V).

A profile (written by experiments/run/calibrate_gpu.py) stores, for one GPU and one resolution:
  - the fitted frame-time model  tau(K, V) = a + b*K + c*(K-1)*V   [ms]
    (K optimization steps per frame; V replayed views batched into steps 2..K),
  - ref_ms: the measured frame time of the original system (reference for relative targets),
  - VRAM numbers used to size memory-dependent settings.

Nothing in here is tuned per GPU: the preference order of (K, V) comes from development scenes
(configs/kv_pareto_dev.json, ranked by held-out quality, not by time), and the profile only says
what each option costs on the current GPU.
"""
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_PARETO = ROOT / "configs" / "kv_pareto_dev.json"


def default_profile_path() -> Path:
    """results/gpu_profiles/<this GPU's name>.json (where calibrate_gpu.py writes by default)."""
    import re
    import torch
    name = torch.cuda.get_device_name(0)
    return ROOT / "results" / "gpu_profiles" / (re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower() + ".json")


def res_key(H: int, W: int) -> str:
    return f"{int(W)}x{int(H)}"


def load_profile(path, H: int, W: int) -> Dict:
    """Return the entry of a gpu_profile.json for resolution HxW (raises if it was not calibrated)."""
    if str(path) == "auto":
        path = default_profile_path()
    prof = json.loads(Path(path).read_text())
    key = res_key(H, W)
    if key not in prof.get("resolutions", {}):
        raise KeyError(f"{path} has no calibration for {key}; run calibrate_gpu.py --H {H} --W {W}")
    entry = dict(prof["resolutions"][key])
    entry["gpu"] = prof.get("gpu")
    entry["vram_total_mb"] = prof.get("vram_total_mb")
    return entry


def predict_ms(entry: Dict, K: int, V: int) -> float:
    a, b, c = entry["cost_model"]["a"], entry["cost_model"]["b"], entry["cost_model"]["c"]
    return a + b * K + c * max(0, K - 1) * V


def load_pareto(path=DEFAULT_PARETO) -> List[Tuple[int, int]]:
    """(K, V) options ordered from best to worst held-out quality on the development scenes."""
    rows = json.loads(Path(path).read_text())["options"]
    rows = sorted(rows, key=lambda r: -r["heldout_final_psnr"])
    return [(int(r["K"]), int(r["V"])) for r in rows]


def choose_kv(entry: Dict, T_ms: float, pareto: Optional[List[Tuple[int, int]]] = None) -> Tuple[int, int]:
    """Best-quality (K, V) whose predicted frame time fits T_ms on this GPU; cheapest option if none fits."""
    pareto = pareto or load_pareto()
    for K, V in pareto:
        if predict_ms(entry, K, V) <= T_ms:
            return K, V
    return min(pareto, key=lambda kv: predict_ms(entry, *kv))


def replay_settings(entry: Dict, n_frames_reservoir: int = 32, frac_of_free: float = 0.10) -> Dict:
    """Reservoir storage that fits in a fraction of the free VRAM measured at calibration time.

    Full-resolution fp32 storage costs (3 rgb + 1 depth) * 4 bytes per pixel; the compressed form
    (uint8 rgb + fp16 depth, see pipeline._compress_replay) costs 5 bytes per pixel at `scale`^2 of the pixels.
    """
    H, W = entry["H"], entry["W"]
    budget = frac_of_free * entry.get("vram_free_mb", entry.get("vram_total_mb", 6000)) * 2 ** 20
    full = n_frames_reservoir * H * W * 16
    if full <= budget:
        return {"size": n_frames_reservoir}
    for scale in (0.5, 0.25):
        if n_frames_reservoir * H * W * scale * scale * 5 <= budget:
            return {"size": n_frames_reservoir, "scale": scale}
    return {"size": max(8, int(budget / (H * W * 0.0625 * 5))), "scale": 0.25}


def max_gaussians(entry: Dict, bytes_per_gaussian: Optional[float] = None, frac_of_free: float = 0.6,
                  floor: int = 200_000) -> int:
    """Gaussian cap from free VRAM. bytes_per_gaussian is measured during calibration when available."""
    bpg = bytes_per_gaussian or entry.get("bytes_per_gaussian") or 1024.0
    free = entry.get("vram_free_mb", entry.get("vram_total_mb", 6000)) * 2 ** 20
    return max(floor, int(frac_of_free * free / bpg))
