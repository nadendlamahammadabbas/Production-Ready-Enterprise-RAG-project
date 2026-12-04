"""
Pytest loads conftest.py before collecting/importing any test module in
this directory, which makes it the right place to apply the Windows
torch/faiss OpenMP-conflict fix (see src/winfix.py) before anything else
in the test suite gets a chance to import torch or faiss.
"""

import src.winfix  # noqa: F401
