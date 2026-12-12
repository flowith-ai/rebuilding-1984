"""Compile two small, local C++17 kernels on first use."""

import os
import shlex
import subprocess as sp
import sys
from pathlib import Path
from .paths import ROOT, LIB, CLOUD, CACHE


def compile_native():
    CACHE.mkdir(parents=True, exist_ok=True)
    for sub, file, target in [("portraits", "buffer.cpp", LIB), ("runner", "cloud.cpp", CLOUD)]:
        src = ROOT / "src" / sub / file
        if target.exists() and target.stat().st_mtime_ns > src.stat().st_mtime_ns:
            continue
        tmp = target.with_suffix(f".{os.getpid()}.tmp")
        cmd = shlex.split(os.getenv("CXX", "c++")) + [
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-fno-math-errno",
        ]
        if sys.platform == "darwin":
            sdk = (
                os.environ.get("SDKROOT")
                or sp.check_output(
                    ["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True
                ).strip()
            )
            cmd.extend(["-dynamiclib", "-isysroot", sdk])
        else:
            cmd.append("-shared")
        if target == LIB:
            cmd.append("-ffast-math")
        sp.run([*cmd, str(src), "-o", str(tmp)], check=True)
        tmp.replace(target)
