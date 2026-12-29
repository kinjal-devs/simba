"""Deterministic, local-first verification of model-generated claims."""

from simba_core.verification.claims import verify_response
from simba_core.verification.prompt import build_candidate_prompt

__all__ = ["build_candidate_prompt", "verify_response"]
