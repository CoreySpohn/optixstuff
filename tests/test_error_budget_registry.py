"""Bonferroni allocations for detector tests with stochastic acceptance."""

from dataclasses import dataclass
from math import fsum

TOTAL_LEVEL = 1e-3
# The remaining 8e-4 covers calibration, information, frame simulation and coverage.
H2_LEVEL = 2e-4


@dataclass(frozen=True)
class Decision:
    """One decision's name, multiplicity of tails and total allocated level."""

    name: str
    tails: int
    level: float

    @property
    def tail_level(self):
        """Return the level of one tail by Bonferroni allocation."""
        return self.level / self.tails


DECISIONS: dict[str, Decision] = {}


def register(name, *, tails, level):
    """Register a stochastic decision during test collection."""
    if name in DECISIONS or tails < 1 or not 0 < level < 1:
        raise ValueError(f"invalid or duplicate stochastic decision {name}")
    decision = Decision(name, tails, level)
    DECISIONS[name] = decision
    return decision


def allocated_level():
    """Sum the levels of all registered decisions."""
    return fsum(decision.level for decision in DECISIONS.values())
