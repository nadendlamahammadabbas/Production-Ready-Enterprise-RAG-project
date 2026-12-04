"""
Windows compatibility shim.

PyTorch and FAISS each bundle their own copy of the Intel OpenMP runtime
(libiomp5md.dll). When both get loaded into the same process on Windows,
the OpenMP runtime detects the duplicate and aborts the process outright
(`Fatal Python error: Aborted`) instead of just warning.

This must be imported BEFORE `torch` or `faiss` anywhere in the program —
that's why every entrypoint (API, CLI scripts, test conftest) imports this
module first, before anything else.

Harmless on Linux/Mac — the env var is simply unused there.
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
