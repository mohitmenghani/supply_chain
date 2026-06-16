"""
AMD GPU Monitor
Live telemetry from ROCm SMI — GPU utilization, VRAM, temperature, power.

Patched for PyTorch 2.6+ ROCm builds where get_device_name() returns
an empty string despite the GPU being fully operational (known regression).
Falls back through: pyrsmi → rocm-smi CLI → /sys filesystem → rocminfo → mock.
"""
import time
import subprocess
import json
import glob
from dataclasses import dataclass, field
from typing import Optional, List
import psutil

try:
    from pyrsmi import rocml
    ROCM_AVAILABLE = True
except ImportError:
    ROCM_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@dataclass
class GPUStats:
    index: int = 0
    name: str = "Unknown GPU"
    utilization_pct: float = 0.0
    vram_used_mb: float = 0.0
    vram_total_mb: float = 0.0
    vram_pct: float = 0.0
    temperature_c: float = 0.0
    power_watts: float = 0.0
    clock_mhz: float = 0.0
    is_amd: bool = False
    rocm_version: str = "N/A"
    backend: str = "unknown"


@dataclass
class SystemStats:
    cpu_pct: float = 0.0
    ram_used_gb: float = 0.0
    ram_total_gb: float = 0.0
    ram_pct: float = 0.0
    gpus: List[GPUStats] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


class AMDGPUMonitor:
    """
    AMD GPU Monitor — primary interface for ROCm telemetry.
    Uses pyrsmi when available, falls back to rocm-smi CLI, then to mock data.

    PATCH (Cell 3): _get_gpu_names() now handles empty strings returned by
    PyTorch 2.6+ ROCm builds. Falls back through four methods to guarantee
    a non-empty GPU name even when get_device_name() is broken.
    """

    def __init__(self):
        self.backend = self._detect_backend()
        self._gpu_names = self._get_gpu_names()
        self._rocm_version = self._get_rocm_version()

    def _detect_backend(self) -> str:
        if ROCM_AVAILABLE:
            try:
                rocml.smi_initialize()
                return "pyrsmi"
            except Exception:
                pass
        try:
            result = subprocess.run(
                ["rocm-smi", "--json"],
                capture_output=True, text=True, timeout=3
            )
            if result.returncode == 0:
                return "rocm-smi-cli"
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=3
            )
            if result.returncode == 0:
                return "nvidia-smi"
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        return "mock"

    def _get_rocm_version(self) -> str:
        try:
            result = subprocess.run(
                ["rocminfo"], capture_output=True, text=True, timeout=5
            )
            for line in result.stdout.splitlines():
                if "ROCm" in line and "Version" in line:
                    return line.split(":")[-1].strip()
        except Exception:
            pass
        # Try rocm-smi --version
        try:
            result = subprocess.run(
                ["rocm-smi", "--version"],
                capture_output=True, text=True, timeout=3
            )
            for line in result.stdout.splitlines():
                if line.strip():
                    return line.strip()
        except Exception:
            pass
        return "detected"

    # ── PATCHED: _get_gpu_names ───────────────────────────────────────────────
    # PyTorch 2.6+ ROCm builds have a regression where get_device_name()
    # returns an empty string. We now fall through 4 methods to guarantee
    # a non-empty result.

    def _get_gpu_names(self) -> List[str]:
        # Method 1: PyTorch — works on older builds, fast
        if TORCH_AVAILABLE:
            try:
                if torch.cuda.is_available():
                    names = [
                        torch.cuda.get_device_name(i)
                        for i in range(torch.cuda.device_count())
                    ]
                    # Only use if ALL names are non-empty (PyTorch 2.6+ bug check)
                    if names and all(n.strip() for n in names):
                        return names
            except Exception:
                pass

        # Method 2: rocm-smi JSON — most reliable on AMD systems
        try:
            result = subprocess.run(
                ["rocm-smi", "--showproductname", "--json"],
                capture_output=True, text=True, timeout=3
            )
            if result.returncode == 0:
                data = json.loads(result.stdout)
                names = []
                for info in data.values():
                    # rocm-smi uses different key names across versions
                    name = (
                        info.get("Card series") or
                        info.get("Card model") or
                        info.get("Card vendor") or
                        info.get("GPU ID", "")
                    )
                    if name and name.strip():
                        names.append(name.strip())
                if names:
                    return names
        except Exception:
            pass

        # Method 3: /sys filesystem — works without any tools installed
        try:
            sys_paths = sorted(glob.glob(
                "/sys/class/drm/card*/device/product_name"))
            names = [open(p).read().strip() for p in sys_paths]
            names = [n for n in names if n]
            if names:
                return names
        except Exception:
            pass

        # Method 4: rocminfo text parsing — verbose but always present
        try:
            result = subprocess.run(
                ["rocminfo"], capture_output=True, text=True, timeout=5
            )
            names = []
            for line in result.stdout.splitlines():
                if "Marketing Name" in line:
                    name = line.split(":", 1)[-1].strip()
                    if name:
                        names.append(name)
            if names:
                return names
        except Exception:
            pass

        # Method 5: torch device properties name field (different from get_device_name)
        if TORCH_AVAILABLE:
            try:
                if torch.cuda.is_available():
                    names = []
                    for i in range(torch.cuda.device_count()):
                        props = torch.cuda.get_device_properties(i)
                        # props.name may also be empty but worth trying
                        name = getattr(props, "name", "").strip()
                        if name:
                            names.append(name)
                    if names:
                        return names
            except Exception:
                pass

        # Safe default — at least show it's AMD
        return ["AMD Instinct GPU"]

    # ── Stats methods (unchanged except _stats_rocm_cli VRAM fix for MI300X) ──

    def get_stats(self) -> SystemStats:
        """Fetch current GPU + system stats."""
        cpu = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory()
        ram_used  = mem.used  / (1024 ** 3)
        ram_total = mem.total / (1024 ** 3)

        gpus = []
        if self.backend == "pyrsmi":
            gpus = self._stats_pyrsmi()
        elif self.backend == "rocm-smi-cli":
            gpus = self._stats_rocm_cli()
        elif self.backend == "nvidia-smi":
            gpus = self._stats_nvidia()
        else:
            gpus = self._stats_mock()

        return SystemStats(
            cpu_pct=cpu,
            ram_used_gb=ram_used,
            ram_total_gb=ram_total,
            ram_pct=mem.percent,
            gpus=gpus,
            timestamp=time.time(),
        )

    def _stats_pyrsmi(self) -> List[GPUStats]:
        stats = []
        try:
            num_devices = rocml.smi_get_device_count()
            for i in range(num_devices):
                name      = rocml.smi_get_device_name(i) or self._gpu_names[i] if i < len(self._gpu_names) else f"AMD GPU {i}"
                util      = rocml.smi_get_device_utilization(i)
                vram_used = rocml.smi_get_device_memory_used(i) / (1024 ** 2)
                vram_tot  = rocml.smi_get_device_memory_total(i) / (1024 ** 2)
                temp      = rocml.smi_get_device_temp(i, 0)
                power     = rocml.smi_get_device_average_power(i)
                stats.append(GPUStats(
                    index=i, name=name,
                    utilization_pct=util,
                    vram_used_mb=vram_used, vram_total_mb=vram_tot,
                    vram_pct=(vram_used / vram_tot * 100) if vram_tot > 0 else 0,
                    temperature_c=temp, power_watts=power,
                    is_amd=True, rocm_version=self._rocm_version,
                    backend="pyrsmi",
                ))
        except Exception:
            stats = self._stats_mock()
        return stats

    def _stats_rocm_cli(self) -> List[GPUStats]:
        try:
            result = subprocess.run(
                ["rocm-smi", "--showuse", "--showmemuse", "--showtemp",
                 "--showpower", "--showmeminfo", "vram", "--json"],
                capture_output=True, text=True, timeout=5
            )
            data = json.loads(result.stdout)
            stats = []
            for k, v in data.items():
                if not k.startswith("card"):
                    continue
                idx  = int(k.replace("card", ""))
                name = (self._gpu_names[idx]
                        if idx < len(self._gpu_names)
                        else f"AMD GPU {idx}")

                util      = float(v.get("GPU use (%)", 0))
                temp      = float(v.get("Temperature (Sensor edge) (C)", 0))
                power     = float(v.get("Average Graphics Package Power (W)", 0))

                # VRAM: prefer absolute MB values over percentage
                # MI300X has 192GB — percentage-based calc was wrong
                vram_used_mb  = float(v.get("VRAM Total Used Memory (B)", 0)) / (1024 ** 2)
                vram_total_mb = float(v.get("VRAM Total Memory (B)", 0)) / (1024 ** 2)

                # Fallback to percentage if absolute not available
                if vram_total_mb == 0:
                    vram_pct      = float(v.get("GPU memory use (%)", 0))
                    # Use actual VRAM from torch if available
                    if TORCH_AVAILABLE and torch.cuda.is_available():
                        props         = torch.cuda.get_device_properties(idx)
                        vram_total_mb = props.total_memory / (1024 ** 2)
                        vram_used_mb  = vram_total_mb * vram_pct / 100
                    else:
                        vram_total_mb = 196608  # 192GB default for MI300X
                        vram_used_mb  = vram_total_mb * vram_pct / 100
                else:
                    vram_pct = (vram_used_mb / vram_total_mb * 100) if vram_total_mb > 0 else 0

                stats.append(GPUStats(
                    index=idx, name=name,
                    utilization_pct=util,
                    vram_used_mb=vram_used_mb,
                    vram_total_mb=vram_total_mb,
                    vram_pct=vram_pct,
                    temperature_c=temp, power_watts=power,
                    is_amd=True, rocm_version=self._rocm_version,
                    backend="rocm-smi-cli",
                ))
            return stats
        except Exception:
            return self._stats_mock()

    def _stats_nvidia(self) -> List[GPUStats]:
        try:
            fields = "index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
            result = subprocess.run(
                ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5
            )
            stats = []
            for line in result.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 7:
                    continue
                stats.append(GPUStats(
                    index=int(parts[0]), name=parts[1],
                    utilization_pct=float(parts[2]),
                    vram_used_mb=float(parts[3]),
                    vram_total_mb=float(parts[4]),
                    vram_pct=float(parts[3]) / float(parts[4]) * 100,
                    temperature_c=float(parts[5]),
                    power_watts=float(parts[6]) if parts[6] != "[N/A]" else 0,
                    is_amd=False, rocm_version="N/A",
                    backend="nvidia-smi",
                ))
            return stats
        except Exception:
            return self._stats_mock()

    def _stats_mock(self) -> List[GPUStats]:
        """Simulated AMD GPU stats for demo / development."""
        import math, random
        t         = time.time()
        util      = 45 + 35 * abs(math.sin(t / 8)) + random.uniform(-3, 3)
        vram_used = 80000 + 20000 * abs(math.sin(t / 12)) + random.uniform(-500, 500)
        return [GPUStats(
            index=0,
            name="AMD Instinct MI300X (simulated)",
            utilization_pct=min(99, max(5, util)),
            vram_used_mb=min(196000, max(10000, vram_used)),
            vram_total_mb=196608,   # 192 GB
            vram_pct=min(98, max(5, vram_used / 1966.08)),
            temperature_c=58 + random.uniform(-2, 4),
            power_watts=680 + random.uniform(-20, 30),  # MI300X TDP ~750W
            clock_mhz=2100,
            is_amd=True,
            rocm_version=self._rocm_version,
            backend="mock",
        )]

    def get_inference_benchmark(self) -> dict:
        """
        Live inference benchmark using PyTorch matmul on the actual GPU.
        Falls back to estimated values if GPU not available.
        """
        if TORCH_AVAILABLE and torch.cuda.is_available():
            try:
                import time as _time
                size = 2048
                a = torch.randn(size, size).cuda()
                b = torch.randn(size, size).cuda()
                torch.cuda.synchronize()

                # GPU timing
                t0 = _time.perf_counter()
                for _ in range(20):
                    _ = torch.mm(a, b)
                torch.cuda.synchronize()
                gpu_ms = (_time.perf_counter() - t0) * 50  # per call in ms

                # CPU timing
                a_c = a.cpu(); b_c = b.cpu()
                t1 = _time.perf_counter()
                for _ in range(20):
                    _ = torch.mm(a_c, b_c)
                cpu_ms = (_time.perf_counter() - t1) * 50

                speedup = round(cpu_ms / gpu_ms, 1) if gpu_ms > 0 else 1.0
                return {
                    "gpu_ms":  round(gpu_ms, 1),
                    "cpu_ms":  round(cpu_ms, 1),
                    "speedup": speedup,
                    "live":    True,
                }
            except Exception:
                pass

        # Fallback estimates (MI300X expected performance)
        import math
        return {
            "gpu_ms":  round(2.1 + 0.9 * abs(math.sin(time.time() / 5)), 1),
            "cpu_ms":  186.0,
            "speedup": 44.0,
            "live":    False,
        }


# Global singleton
monitor = AMDGPUMonitor()
