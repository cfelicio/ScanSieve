# -*- mode: python ; coding: utf-8 -*-

import os
import sys
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

sys.path.insert(0, os.path.abspath("src"))

datas = []
binaries = []
hiddenimports = [
    "scansieve",
    "scansieve.cli",
    "scansieve.desktop",
    "scansieve.config",
    "scansieve.db",
    "scansieve.imaging",
    "scansieve.ai",
    "scansieve.export",
    "scansieve.web",
    "scansieve.web.routes",
    "scansieve.web.routes.api",
    "sqlite3",
]

datas += collect_data_files("scansieve")

for pkg in ("numpy", "PIL", "tifffile", "imagecodecs", "cv2", "pydantic", "typer"):
    tmp_datas, tmp_binaries, tmp_hidden = collect_all(pkg)
    datas += tmp_datas
    binaries += tmp_binaries
    hiddenimports += tmp_hidden

hiddenimports += collect_submodules("scansieve")
hiddenimports += collect_submodules("imagecodecs")

a = Analysis(
    ["src/scansieve/desktop.py"],
    pathex=["src"],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["torch", "torchvision", "torchaudio", "tkinter", "matplotlib"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ScanSieve",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ScanSieve",
)
