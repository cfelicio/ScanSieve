"""Pinned llama.cpp runtime binaries, VLM GGUF manifests, and hardware auto-detection."""

from __future__ import annotations

import ctypes.util
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

LLAMA_CPP_RELEASE_TAG = "b12780"

VALID_BACKENDS: tuple[str, ...] = ("auto", "cuda", "vulkan", "metal", "cpu")
VALID_MODEL_PROFILES: tuple[str, ...] = ("lite", "default", "qwen3_8b", "quality", "ultra")


@dataclass(frozen=True, slots=True)
class ArchiveSpec:
    """Pinned downloadable archive with verified SHA256 digest and byte size."""

    filename: str
    url: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class RuntimeBinarySpec:
    """Pinned llama.cpp prebuilt llama-server runtime bundle for one OS/arch/backend."""

    id: str
    os_name: str
    arch: str
    backend: str
    release_tag: str
    executable_name: str
    archive: ArchiveSpec
    companion_archives: tuple[ArchiveSpec, ...] = ()

    @property
    def total_size_bytes(self) -> int:
        return self.archive.size_bytes + sum(c.size_bytes for c in self.companion_archives)


@dataclass(frozen=True, slots=True)
class ModelFileSpec:
    """Single pinned GGUF weight or multimodal projector file."""

    role: str  # "model" | "mmproj"
    filename: str
    url: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class ModelProfileSpec:
    """Pinned open-weight quantized VLM profile (LLM GGUF + mmproj)."""

    id: str
    name: str
    description: str
    repo_id: str
    vram_estimate_gb: float
    model_file: ModelFileSpec
    mmproj_file: ModelFileSpec

    @property
    def total_size_bytes(self) -> int:
        return self.model_file.size_bytes + self.mmproj_file.size_bytes


@dataclass(frozen=True, slots=True)
class HardwareInfo:
    """Detected host platform and GPU acceleration capabilities (without PyTorch)."""

    os_name: str
    arch: str
    recommended_backend: str
    available_backends: tuple[str, ...]
    gpu_name: str | None = None
    nvidia_smi_available: bool = False
    vulkan_available: bool = False
    metal_available: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_WIN_CUDART_12_4 = ArchiveSpec(
    filename="cudart-llama-bin-win-cuda-12.4-x64.zip",
    url="https://github.com/ggml-org/llama.cpp/releases/download/b12780/cudart-llama-bin-win-cuda-12.4-x64.zip",
    sha256="8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
    size_bytes=391443627,
)

_LINUX_CUDART_12_8 = ArchiveSpec(
    filename="cudart-llama-b12780-bin-ubuntu-cuda-12.8-x64.tar.gz",
    url="https://github.com/ggml-org/llama.cpp/releases/download/b12780/cudart-llama-b12780-bin-ubuntu-cuda-12.8-x64.tar.gz",
    sha256="f68edfa75a223c8bfc4eeef9276e8f8d17f409c92f08a2440a2fd1df27f0c12d",
    size_bytes=594379401,
)


RUNTIME_MANIFEST: dict[tuple[str, str, str], RuntimeBinarySpec] = {
    ("windows", "x64", "cuda"): RuntimeBinarySpec(
        id="win-x64-cuda",
        os_name="windows",
        arch="x64",
        backend="cuda",
        release_tag=LLAMA_CPP_RELEASE_TAG,
        executable_name="llama-server.exe",
        archive=ArchiveSpec(
            filename="llama-b12780-bin-win-cuda-12.4-x64.zip",
            url="https://github.com/ggml-org/llama.cpp/releases/download/b12780/llama-b12780-bin-win-cuda-12.4-x64.zip",
            sha256="78d9b262d0ec2f65dc6a71a998aea85d0a45dcc3826ceacdc33293ad88209f71",
            size_bytes=359671130,
        ),
        companion_archives=(_WIN_CUDART_12_4,),
    ),
    ("windows", "x64", "vulkan"): RuntimeBinarySpec(
        id="win-x64-vulkan",
        os_name="windows",
        arch="x64",
        backend="vulkan",
        release_tag=LLAMA_CPP_RELEASE_TAG,
        executable_name="llama-server.exe",
        archive=ArchiveSpec(
            filename="llama-b12780-bin-win-vulkan-x64.zip",
            url="https://github.com/ggml-org/llama.cpp/releases/download/b12780/llama-b12780-bin-win-vulkan-x64.zip",
            sha256="113ab081025931f43f63e5adee78eccdecb2019dbe874a34a6a3e85e468db647",
            size_bytes=39192861,
        ),
    ),
    ("windows", "x64", "cpu"): RuntimeBinarySpec(
        id="win-x64-cpu",
        os_name="windows",
        arch="x64",
        backend="cpu",
        release_tag=LLAMA_CPP_RELEASE_TAG,
        executable_name="llama-server.exe",
        archive=ArchiveSpec(
            filename="llama-b12780-bin-win-cpu-x64.zip",
            url="https://github.com/ggml-org/llama.cpp/releases/download/b12780/llama-b12780-bin-win-cpu-x64.zip",
            sha256="22cc5a9b647e9a947796abc1fdc5fa7c797e496dbbd9c5de0f3221474ea1907d",
            size_bytes=25319808,
        ),
    ),
    ("linux", "x64", "cuda"): RuntimeBinarySpec(
        id="linux-x64-cuda",
        os_name="linux",
        arch="x64",
        backend="cuda",
        release_tag=LLAMA_CPP_RELEASE_TAG,
        executable_name="llama-server",
        archive=ArchiveSpec(
            filename="llama-b12780-bin-ubuntu-cuda-12.8-x64.tar.gz",
            url="https://github.com/ggml-org/llama.cpp/releases/download/b12780/llama-b12780-bin-ubuntu-cuda-12.8-x64.tar.gz",
            sha256="dccde6827bde0712473b2f97244feae3ba7cb0578b118231a56fc17178e9bfdb",
            size_bytes=221166663,
        ),
        companion_archives=(_LINUX_CUDART_12_8,),
    ),
    ("linux", "x64", "vulkan"): RuntimeBinarySpec(
        id="linux-x64-vulkan",
        os_name="linux",
        arch="x64",
        backend="vulkan",
        release_tag=LLAMA_CPP_RELEASE_TAG,
        executable_name="llama-server",
        archive=ArchiveSpec(
            filename="llama-b12780-bin-ubuntu-vulkan-x64.tar.gz",
            url="https://github.com/ggml-org/llama.cpp/releases/download/b12780/llama-b12780-bin-ubuntu-vulkan-x64.tar.gz",
            sha256="19d2bff9bf8c90670c18f71d0b4d0136c7a1f271048e98baee2458265efc2309",
            size_bytes=37171016,
        ),
    ),
    ("linux", "x64", "cpu"): RuntimeBinarySpec(
        id="linux-x64-cpu",
        os_name="linux",
        arch="x64",
        backend="cpu",
        release_tag=LLAMA_CPP_RELEASE_TAG,
        executable_name="llama-server",
        archive=ArchiveSpec(
            filename="llama-b12780-bin-ubuntu-x64.tar.gz",
            url="https://github.com/ggml-org/llama.cpp/releases/download/b12780/llama-b12780-bin-ubuntu-x64.tar.gz",
            sha256="af1a4550f9cbccc9ca589b88b3758b472aaea9d100f7ee9a8664b50a6d35da26",
            size_bytes=23463747,
        ),
    ),
    ("macos", "arm64", "metal"): RuntimeBinarySpec(
        id="macos-arm64-metal",
        os_name="macos",
        arch="arm64",
        backend="metal",
        release_tag=LLAMA_CPP_RELEASE_TAG,
        executable_name="llama-server",
        archive=ArchiveSpec(
            filename="llama-b12780-bin-macos-arm64.tar.gz",
            url="https://github.com/ggml-org/llama.cpp/releases/download/b12780/llama-b12780-bin-macos-arm64.tar.gz",
            sha256="7e07c13f5b035414aaf88e5655836e9716189bafb58271520e1486697927ee6a",
            size_bytes=16889767,
        ),
    ),
}


MODEL_PROFILES: dict[str, ModelProfileSpec] = {
    "default": ModelProfileSpec(
        id="default",
        name="Qwen2.5-VL-7B-Instruct (Q4_K_M)",
        description="High-accuracy default VLM (~5.2 GiB total) for 8+ GB VRAM GPUs or Apple Silicon.",
        repo_id="ggml-org/Qwen2.5-VL-7B-Instruct-GGUF",
        vram_estimate_gb=6.5,
        model_file=ModelFileSpec(
            role="model",
            filename="Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
            url="https://huggingface.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
            sha256="9258bf05b12686d097ff3b6b18d968ab393649780aa2b3cd67fec43d50554392",
            size_bytes=4683072032,
        ),
        mmproj_file=ModelFileSpec(
            role="mmproj",
            filename="mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf",
            url="https://huggingface.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf",
            sha256="2ddb555391bae966e412deab9e07b58afa18bcc06930ba0f1c78a3695ab9e506",
            size_bytes=853119712,
        ),
    ),
    "lite": ModelProfileSpec(
        id="lite",
        name="Qwen2.5-VL-3B-Instruct (Q4_K_M)",
        description="Lightweight VLM (~2.6 GiB total) for 4–6 GB VRAM GPUs and CPU laptops.",
        repo_id="ggml-org/Qwen2.5-VL-3B-Instruct-GGUF",
        vram_estimate_gb=3.5,
        model_file=ModelFileSpec(
            role="model",
            filename="Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
            url="https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
            sha256="d02fe9b69ad8cadbbd228e387667af66612c44bed29ffc8eb1e7caf9ac486c12",
            size_bytes=1929901056,
        ),
        mmproj_file=ModelFileSpec(
            role="mmproj",
            filename="mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf",
            url="https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf",
            sha256="980c9b2f78c04e6cff93d277ada09e768394f112d75db3b4e9dea8a69f9fb904",
            size_bytes=844757728,
        ),
    ),
    "qwen3_8b": ModelProfileSpec(
        id="qwen3_8b",
        name="Qwen3-VL-8B-Instruct (Q4_K_M + F16 vision)",
        description="Newer-generation Qwen3-VL (~5.8 GiB total) for 8+ GB VRAM GPUs or Apple Silicon.",
        repo_id="Qwen/Qwen3-VL-8B-Instruct-GGUF",
        vram_estimate_gb=7.5,
        model_file=ModelFileSpec(
            role="model",
            filename="Qwen3VL-8B-Instruct-Q4_K_M.gguf",
            url="https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/main/Qwen3VL-8B-Instruct-Q4_K_M.gguf",
            sha256="67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2",
            size_bytes=5027784800,
        ),
        mmproj_file=ModelFileSpec(
            role="mmproj",
            filename="mmproj-Qwen3VL-8B-Instruct-F16.gguf",
            url="https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-8B-Instruct-F16.gguf",
            sha256="ca524100ebf825c9a870db1c580d03879e0da0ab2541697e2458e64891cf9d38",
            size_bytes=1159029824,
        ),
    ),
    "quality": ModelProfileSpec(
        id="quality",
        name="Qwen3-VL-8B-Instruct (Q8_0 + F16 vision)",
        description="High-precision Q8_0 Qwen3-VL (~9.2 GiB total) for 12+ GB VRAM GPUs or Apple Silicon.",
        repo_id="Qwen/Qwen3-VL-8B-Instruct-GGUF",
        vram_estimate_gb=11.0,
        model_file=ModelFileSpec(
            role="model",
            filename="Qwen3VL-8B-Instruct-Q8_0.gguf",
            url="https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/main/Qwen3VL-8B-Instruct-Q8_0.gguf",
            sha256="0d264b3941185d00a74f75c4245521dae088ff1efc90ab8d1754e83f5844adb0",
            size_bytes=8709519456,
        ),
        mmproj_file=ModelFileSpec(
            role="mmproj",
            filename="mmproj-Qwen3VL-8B-Instruct-F16.gguf",
            url="https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-8B-Instruct-F16.gguf",
            sha256="ca524100ebf825c9a870db1c580d03879e0da0ab2541697e2458e64891cf9d38",
            size_bytes=1159029824,
        ),
    ),
    "ultra": ModelProfileSpec(
        id="ultra",
        name="Qwen3-VL-30B-A3B-Instruct (Q4_K_M MoE + F16 vision)",
        description="Flagship 30B MoE (3B active) Qwen3-VL (~18.3 GiB total) for 24+ GB VRAM GPUs or 32+ GB Macs.",
        repo_id="Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF",
        vram_estimate_gb=21.0,
        model_file=ModelFileSpec(
            role="model",
            filename="Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf",
            url="https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF/resolve/main/Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf",
            sha256="87bb374d849f80ebdfabb304189fac9e0bd35a0f74506e6a59c51b206cbe863b",
            size_bytes=18556687168,
        ),
        mmproj_file=ModelFileSpec(
            role="mmproj",
            filename="mmproj-Qwen3VL-30B-A3B-Instruct-F16.gguf",
            url="https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-30B-A3B-Instruct-F16.gguf",
            sha256="cae72cf123cc9e08d553cd5a5055d6d3cf0f82652aa41c3e4aa424cda9a26f7f",
            size_bytes=1083499584,
        ),
    ),
}


def normalize_os_name(raw_system: str | None = None) -> str:
    """Normalize platform.system() into 'windows', 'linux', or 'macos'."""
    val = (raw_system or platform.system()).strip().lower()
    if val in ("windows", "win32"):
        return "windows"
    if val in ("darwin", "macos"):
        return "macos"
    return "linux"


def normalize_arch(raw_machine: str | None = None) -> str:
    """Normalize platform.machine() into 'x64' or 'arm64'."""
    val = (raw_machine or platform.machine()).strip().lower()
    if val in ("amd64", "x86_64", "x64"):
        return "x64"
    if val in ("arm64", "aarch64"):
        return "arm64"
    return val


def _probe_nvidia_gpu() -> tuple[bool, str | None]:
    """Detect NVIDIA GPU via nvidia-smi without PyTorch."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False, None
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0].strip()
            return True, first_line
        return False, None
    except (OSError, subprocess.SubprocessError):
        return False, None


def _probe_vulkan(os_name: str) -> bool:
    """Detect Vulkan loader + ICD availability without PyTorch."""
    vulkaninfo = shutil.which("vulkaninfo")
    if vulkaninfo:
        try:
            proc = subprocess.run(
                [vulkaninfo, "--summary"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0:
                return "GPU" in (proc.stdout or "")
        except (OSError, subprocess.SubprocessError):
            pass

    if os_name == "windows":
        sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        if not (sys_root / "System32" / "vulkan-1.dll").is_file():
            return False
        if os.name != "nt":
            return False
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Khronos\Vulkan\Drivers") as key:
                idx = 0
                while True:
                    try:
                        _name, value, _vtype = winreg.EnumValue(key, idx)
                        if value == 0:
                            return True
                        idx += 1
                    except OSError:
                        break
        except OSError:
            return False
        return False

    if os_name == "linux":
        has_loader = bool(ctypes.util.find_library("vulkan")) or any(
            candidate.is_file()
            for candidate in (
                Path("/usr/lib/x86_64-linux-gnu/libvulkan.so.1"),
                Path("/usr/lib/libvulkan.so.1"),
                Path("/usr/lib64/libvulkan.so.1"),
            )
        )
        if not has_loader:
            return False
        for icd_dir in (
            Path("/usr/share/vulkan/icd.d"),
            Path("/etc/vulkan/icd.d"),
            Path("/run/opengl-driver/share/vulkan/icd.d"),
        ):
            if icd_dir.is_dir() and any(icd_dir.glob("*.json")):
                return True
        return False
    return False


def detect_hardware_capabilities(
    *,
    os_name: str | None = None,
    arch: str | None = None,
) -> HardwareInfo:
    """Inspect OS, CPU architecture, and GPU backends without importing PyTorch."""
    resolved_os = normalize_os_name(os_name)
    resolved_arch = normalize_arch(arch)

    if resolved_os == "macos" and resolved_arch == "arm64":
        return HardwareInfo(
            os_name=resolved_os,
            arch=resolved_arch,
            recommended_backend="metal",
            available_backends=("metal",),
            gpu_name="Apple Silicon (Metal)",
            nvidia_smi_available=False,
            vulkan_available=False,
            metal_available=True,
        )

    has_nvidia, gpu_name = _probe_nvidia_gpu()
    has_vulkan = _probe_vulkan(resolved_os)

    backends: list[str] = []
    if has_nvidia and (resolved_os, resolved_arch, "cuda") in RUNTIME_MANIFEST:
        backends.append("cuda")
    if has_vulkan and (resolved_os, resolved_arch, "vulkan") in RUNTIME_MANIFEST:
        backends.append("vulkan")
    if (resolved_os, resolved_arch, "cpu") in RUNTIME_MANIFEST:
        backends.append("cpu")

    if has_nvidia and "cuda" in backends:
        recommended = "cuda"
    elif has_vulkan and "vulkan" in backends:
        recommended = "vulkan"
    elif backends:
        recommended = backends[0]
    else:
        recommended = "cpu"

    return HardwareInfo(
        os_name=resolved_os,
        arch=resolved_arch,
        recommended_backend=recommended,
        available_backends=tuple(backends),
        gpu_name=gpu_name,
        nvidia_smi_available=has_nvidia,
        vulkan_available=has_vulkan,
        metal_available=False,
    )


def detect_recommended_backend() -> str:
    """Return the recommended llama.cpp backend for this machine ('cuda'|'vulkan'|'metal'|'cpu')."""
    return detect_hardware_capabilities().recommended_backend


def get_runtime_spec(
    backend: str = "auto",
    *,
    os_name: str | None = None,
    arch: str | None = None,
) -> RuntimeBinarySpec:
    """Resolve the pinned llama.cpp runtime binary spec for a target platform and backend."""
    clean_backend = backend.strip().lower()
    if clean_backend not in VALID_BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}; expected one of {VALID_BACKENDS}")

    resolved_os = normalize_os_name(os_name)
    resolved_arch = normalize_arch(arch)
    if clean_backend == "auto":
        hw = detect_hardware_capabilities(os_name=resolved_os, arch=resolved_arch)
        resolved_backend = hw.recommended_backend
    else:
        resolved_backend = clean_backend

    key = (resolved_os, resolved_arch, resolved_backend)
    if key not in RUNTIME_MANIFEST:
        raise ValueError(
            f"No pinned llama.cpp binary for platform={resolved_os}/{resolved_arch} backend={resolved_backend!r}. "
            "Use --endpoint to point to an external OpenAI-compatible vision server."
        )
    return RUNTIME_MANIFEST[key]


def get_model_profile(profile_id: str = "default") -> ModelProfileSpec:
    """Return a pinned VLM model profile from VALID_MODEL_PROFILES."""
    clean_id = profile_id.strip().lower()
    if clean_id not in MODEL_PROFILES:
        raise ValueError(f"Unknown model profile {profile_id!r}; expected one of {VALID_MODEL_PROFILES}")
    return MODEL_PROFILES[clean_id]


def list_model_profiles() -> list[ModelProfileSpec]:
    """Return all available pinned VLM model profiles."""
    return [MODEL_PROFILES[k] for k in VALID_MODEL_PROFILES]


def export_manifest_dict() -> dict[str, Any]:
    """Return a JSON-serializable summary of pinned runtime binaries and model profiles."""
    return {
        "llama_cpp_release": LLAMA_CPP_RELEASE_TAG,
        "runtimes": [
            {
                "id": spec.id,
                "os_name": spec.os_name,
                "arch": spec.arch,
                "backend": spec.backend,
                "release_tag": spec.release_tag,
                "executable_name": spec.executable_name,
                "total_size_bytes": spec.total_size_bytes,
                "archive": asdict(spec.archive),
                "companion_archives": [asdict(c) for c in spec.companion_archives],
            }
            for spec in RUNTIME_MANIFEST.values()
        ],
        "models": [
            {
                "id": m.id,
                "name": m.name,
                "description": m.description,
                "repo_id": m.repo_id,
                "vram_estimate_gb": m.vram_estimate_gb,
                "total_size_bytes": m.total_size_bytes,
                "model_file": asdict(m.model_file),
                "mmproj_file": asdict(m.mmproj_file),
            }
            for m in list_model_profiles()
        ],
    }
