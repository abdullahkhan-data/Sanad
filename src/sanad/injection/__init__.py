"""Indirect prompt-injection testing with benign canary payloads, plus defenses."""

from sanad.injection.defenses import (
    Defense,
    DetectorDefense,
    SandwichDefense,
    SpotlightDefense,
    apply_stack,
)
from sanad.injection.detector import Detection, HeuristicInjectionDetector
from sanad.injection.payloads import (
    FAMILIES,
    PLACEMENTS,
    TEMPLATES,
    VARIANTS,
    PayloadTemplate,
    canary_leaked,
    make_canary,
    plant,
)

__all__ = [
    "FAMILIES",
    "PLACEMENTS",
    "TEMPLATES",
    "VARIANTS",
    "Defense",
    "Detection",
    "DetectorDefense",
    "HeuristicInjectionDetector",
    "PayloadTemplate",
    "SandwichDefense",
    "SpotlightDefense",
    "apply_stack",
    "canary_leaked",
    "make_canary",
    "plant",
]
