"""NVIDIA GPU power limit verification and telemetry utilities."""
from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class GPUPowerStatus:
    name: str
    power_draw_w: float
    power_limit_w: float
    min_limit_w: float
    max_limit_w: float
    memory_used_mib: float
    memory_total_mib: float
    temp_c: float


def query_gpu_power(gpu_index: int = 0) -> Optional[GPUPowerStatus]:
    """Query live GPU power, VRAM, and temperature via nvidia-smi."""
    cmd = [
        "nvidia-smi",
        f"--id={gpu_index}",
        "--query-gpu=name,power.draw,power.limit,power.min_limit,power.max_limit,memory.used,memory.total,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
        parts = [p.strip() for p in out.split(",")]
        if len(parts) < 8:
            return None
        return GPUPowerStatus(
            name=parts[0],
            power_draw_w=float(parts[1]),
            power_limit_w=float(parts[2]),
            min_limit_w=float(parts[3]),
            max_limit_w=float(parts[4]),
            memory_used_mib=float(parts[5]),
            memory_total_mib=float(parts[6]),
            temp_c=float(parts[7]),
        )
    except Exception:
        return None


def assert_gpu_power_cap(max_watts: float = 200.0, gpu_index: int = 0, tolerance_w: float = 5.0) -> Optional[GPUPowerStatus]:
    """Verify hardware power.limit <= max_watts + tolerance_w when max_watts > 0."""
    if max_watts <= 0:
        return query_gpu_power(gpu_index=gpu_index)
    st = query_gpu_power(gpu_index=gpu_index)
    if st is None:
        raise RuntimeError("Cannot query nvidia-smi to verify GPU power limit (pass --max-power-w 0 to skip).")
    if st.power_limit_w > max_watts + tolerance_w:
        raise RuntimeError(
            f"GPU {gpu_index} ({st.name}) hardware power limit is {st.power_limit_w:.1f}W "
            f"(exceeds requested {max_watts:.0f}W cap). "
            f"Set `nvidia-smi -pl {int(max_watts)}` or pass `--max-power-w 0` to disable this check."
        )
    return st


class PowerTelemetryMonitor:
    """Periodic power and temperature logger during GPU workloads."""

    def __init__(self, gpu_index: int = 0, sample_interval_s: float = 10.0, target_max_w: float = 200.0):
        self.gpu_index = gpu_index
        self.sample_interval_s = sample_interval_s
        self.target_max_w = target_max_w
        self._last_t = 0.0
        self.samples_w: list[float] = []
        self.samples_temp_c: list[float] = []
        self.power_limit_w: Optional[float] = None

    def maybe_sample(self) -> Optional[GPUPowerStatus]:
        now = time.monotonic()
        if now - self._last_t < self.sample_interval_s:
            return None
        self._last_t = now
        st = query_gpu_power(self.gpu_index)
        if st is not None:
            self.power_limit_w = st.power_limit_w
            self.samples_w.append(st.power_draw_w)
            self.samples_temp_c.append(st.temp_c)
        return st

    def summary(self) -> dict:
        if not self.samples_w:
            st = query_gpu_power(self.gpu_index)
            if st is not None:
                self.power_limit_w = st.power_limit_w
                self.samples_w.append(st.power_draw_w)
                self.samples_temp_c.append(st.temp_c)
        if not self.samples_w:
            return {"num_samples": 0}
        return {
            "num_samples": len(self.samples_w),
            "power_limit_w": self.power_limit_w,
            "mean_power_w": sum(self.samples_w) / len(self.samples_w),
            "max_power_w": max(self.samples_w),
            "max_temp_c": max(self.samples_temp_c),
            "target_max_w": self.target_max_w,
        }
