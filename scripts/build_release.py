"""Build a self-contained portable ScanSieve release folder (zero Python install required)."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _archive_name() -> str:
    sys_name = platform.system().lower()
    os_slug = "windows" if sys_name == "windows" else ("macos" if sys_name == "darwin" else "linux")
    machine = platform.machine().lower()
    arch_slug = "x64" if machine in ("amd64", "x86_64", "x64") else ("arm64" if machine in ("arm64", "aarch64") else machine)
    ext = "zip" if os_slug == "windows" else "tar.gz"
    return f"ScanSieve-portable-{os_slug}-{arch_slug}.{ext}"


def build_portable_release(
    *,
    release_dir: Path,
    work_dir: Path,
    create_zip: bool = True,
) -> Path:
    spec_path = PROJECT_ROOT / "scansieve.spec"
    if not spec_path.is_file():
        raise FileNotFoundError(f"Missing PyInstaller spec file: {spec_path}")

    pyinstaller_dist = work_dir / "dist"
    pyinstaller_work = work_dir / "work"
    for p in (pyinstaller_dist, pyinstaller_work):
        if p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--distpath",
            str(pyinstaller_dist),
            "--workpath",
            str(pyinstaller_work),
            str(spec_path),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )

    built_bundle = pyinstaller_dist / "ScanSieve"
    if not built_bundle.is_dir():
        raise RuntimeError(f"Expected PyInstaller output folder at {built_bundle}")

    staged_bundle = release_dir / "ScanSieve"
    if staged_bundle.exists():
        shutil.rmtree(staged_bundle)
    release_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(built_bundle, staged_bundle)

    # Include user docs & licenses in the portable folder
    for doc_name in ("README.md", "LICENSE", "THIRD_PARTY_LICENSES.md"):
        src_doc = PROJECT_ROOT / doc_name
        if src_doc.is_file():
            shutil.copy2(src_doc, staged_bundle / doc_name)

    # Create portable data/ directory inside the bundle so users see where state lives
    (staged_bundle / "data").mkdir(exist_ok=True)

    # Smoke-test the frozen binary
    exe_name = "ScanSieve.exe" if os.name == "nt" else "ScanSieve"
    exe_path = staged_bundle / exe_name
    if not exe_path.is_file():
        raise RuntimeError(f"Expected executable at {exe_path}")
    subprocess.run([str(exe_path), "--help"], cwd=staged_bundle, check=True, capture_output=True)

    if create_zip:
        archive_path = release_dir / _archive_name()
        if archive_path.exists():
            archive_path.unlink()
        if archive_path.name.endswith(".tar.gz"):
            # Preserve POSIX executable permissions and symlinks on macOS/Linux
            with tarfile.open(archive_path, "w:gz") as tf:
                tf.add(staged_bundle, arcname="ScanSieve")
        else:
            with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for item in staged_bundle.rglob("*"):
                    if item.is_file():
                        zf.write(item, Path("ScanSieve") / item.relative_to(staged_bundle))

    return staged_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Build portable ScanSieve release folder.")
    parser.add_argument("--release-dir", default="release", help="Output release folder (default: release)")
    parser.add_argument("--work-dir", default="build/portable", help="PyInstaller work folder")
    parser.add_argument("--no-zip", action="store_true", help="Skip creating .zip archive")
    args = parser.parse_args()

    out = build_portable_release(
        release_dir=(PROJECT_ROOT / args.release_dir).resolve(),
        work_dir=(PROJECT_ROOT / args.work_dir).resolve(),
        create_zip=not args.no_zip,
    )
    print(f"Portable release built at: {out}")


if __name__ == "__main__":
    main()
