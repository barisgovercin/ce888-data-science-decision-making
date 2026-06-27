"""
pytest configuration — ensures project root is on sys.path so tests
can import agents/ and tools/ without installing the package.
"""
import os
import sys

# Add project root (parent of tests/) to sys.path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
