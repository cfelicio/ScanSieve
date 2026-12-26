# Third-Party Licenses & Notices

ScanSieve (`AGPL-3.0-or-later`) relies on the open-source Python packages below and can optionally download external runtime binaries and model weights on demand into `data/runtime/`.

## Core Python Dependencies (Installed in `.venv`)

| Component | License | Upstream / Notes |
| --- | --- | --- |
| **tifffile** | BSD-3-Clause | https://github.com/cgohlke/tifffile |
| **imagecodecs** | BSD-3-Clause | https://github.com/cgohlke/imagecodecs (bundles ZSTD, Deflate, LZW, JPEG, AVIF, WebP codecs) |
| **NumPy** | BSD-3-Clause | https://numpy.org/ |
| **OpenCV (`opencv-python-headless`)** | Apache-2.0 | https://github.com/opencv/opencv-python |
| **Pillow** | MIT-CMU | https://python-pillow.org/ |
| **LittleCMS2 (`lcms2`)** | MIT | Bundled via Pillow `ImageCms` for ICC profile transforms |
| **Pydantic** (`pydantic`, `pydantic-core`, `annotated-types`, `typing-inspection`) | MIT | https://github.com/pydantic/pydantic |
| **Typer** (`typer`, `rich`, `markdown-it-py`, `mdurl`, `Pygments`, `shellingham`, `annotated-doc`) | MIT / BSD-2-Clause | https://github.com/tiangolo/typer |
| **typing_extensions** | PSF-2.0 | https://github.com/python/typing_extensions |

## Development, Test & Packaging Dependencies (`[project.optional-dependencies]`)

| Component | License | Upstream / Notes |
| --- | --- | --- |
| **pytest** (`pytest`, `pluggy`, `iniconfig`, `packaging`, `colorama`) | MIT / Apache-2.0 / BSD-3-Clause | https://github.com/pytest-dev/pytest |
| **ruff** | MIT | https://github.com/astral-sh/ruff |
| **Playwright (`playwright`)** | Apache-2.0 | https://github.com/microsoft/playwright-python (optional `ui` smoke test extra) |
| **PyInstaller** (`pyinstaller`, `pyinstaller-hooks-contrib`, `altgraph`, `pefile`, `pywin32-ctypes`) | GPL-2.0-or-later with Bootloader Exception / Apache-2.0 / MIT / BSD-3-Clause | https://github.com/pyinstaller/pyinstaller (optional `release` portable bundler; bootloader exception permits bundling ScanSieve under AGPL-3.0-or-later) |

## Optional On-Demand Local AI Runtime (`data/runtime/`)

Nothing in this section is bundled in the repository or required in `--no-ai` mode; components are downloaded only when explicitly requested via `scansieve ai download` or the Settings UI.

| Component | License | Notes & Upstream |
| --- | --- | --- |
| **llama.cpp (`llama-server`)** | MIT | https://github.com/ggml-org/llama.cpp (CUDA companion DLLs/libraries are subject to NVIDIA CUDA EULA redistribution terms where applicable) |
| **Qwen2.5-VL-7B-Instruct (GGUF)** | Apache-2.0 | https://huggingface.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF |
| **Qwen2.5-VL-3B-Instruct (GGUF)** | Qwen Research License | https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF (please review upstream license terms before commercial use) |
| **Qwen3-VL-8B-Instruct (GGUF)** | Apache-2.0 | https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF |
| **Qwen3-VL-30B-A3B-Instruct (GGUF)** | Apache-2.0 | https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF |

## Optional External System Tools

| Component | License | Notes |
| --- | --- | --- |
| **ExifTool** | GPL-1.0-or-later OR Artistic-1.0-Perl | https://exiftool.org/ (auto-detected from `PATH` when installed; ScanSieve falls back to pure-Python TIFF/EXIF/XMP writing when absent) |
