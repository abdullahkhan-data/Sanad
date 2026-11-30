"""Seeded query perturbations: Arabizi, diacritics, orthography, keyboard typos, dialect."""

from sanad.robustness.arabizi import to_arabizi
from sanad.robustness.dialect import DIALECT_LEXICON, Dialect, to_dialect
from sanad.robustness.perturb import (
    ArabiziPerturbation,
    DiacriticsPerturbation,
    DialectPerturbation,
    KeyboardTypoPerturbation,
    OrthographicPerturbation,
    Perturbation,
    perturb,
)

__all__ = [
    "DIALECT_LEXICON",
    "ArabiziPerturbation",
    "DiacriticsPerturbation",
    "Dialect",
    "DialectPerturbation",
    "KeyboardTypoPerturbation",
    "OrthographicPerturbation",
    "Perturbation",
    "perturb",
    "to_arabizi",
    "to_dialect",
]
