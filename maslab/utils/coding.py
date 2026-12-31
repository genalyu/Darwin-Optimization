"""Use the training verifier even when evaluation.py runs from maslab/."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from marti.verifiers.verify_coding import verify_answer, verify_code

__all__ = ["verify_answer", "verify_code"]
