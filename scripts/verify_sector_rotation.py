#!/usr/bin/env python3
"""Compatibility entry point for the sector rotation report."""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.rotation.engine import *  # noqa: F403 - preserve research imports
from experiments.rotation.cli import main

if __name__ == "__main__":
    main(sys.argv[1:] or ["legacy"])
