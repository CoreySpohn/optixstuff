"""Static Bonferroni allocations for detector tests with stochastic acceptance."""

import ast
from dataclasses import dataclass
from itertools import combinations_with_replacement, product
from math import fsum
from pathlib import Path

import pytest

TOTAL_LEVEL = 1e-3
H2_LEVEL = 2e-4
SIGNALS = (0.01, 1.0, 100.0)
OFFSETS = (None, 3.0)
DRAW_CASES = (
    ("IdealDetector", (None,)),
    (
        "PoissonDetector",
        (None, "dark_current_e_per_pixel_s", "clock_induced_charge_e_per_pixel_frame"),
    ),
    (
        "Detector",
        (
            None,
            "dark_current_e_per_pixel_s",
            "clock_induced_charge_e_per_pixel_frame",
            "read_noise_e_rms",
            "excess_noise_factor_sq",
        ),
    ),
    (
        "GaussianDetector",
        (
            None,
            "dark_current_e_per_pixel_s",
            "clock_induced_charge_e_per_pixel_frame",
            "read_noise_e_rms",
            "excess_noise_factor_sq",
        ),
    ),
    ("DeliveredVarianceDetector", (None,)),
    (
        "EMCCDDetector",
        (
            None,
            "dark_current_e_per_pixel_s",
            "clock_induced_charge_e_per_pixel_frame",
            "read_noise_e_rms",
        ),
    ),
)

FRAME_RATES = (0.01, 0.1, 1.0)
_EXACT_FIELDS = [(name, fields) for name, fields in DRAW_CASES if name != "Detector"]
_GAUSSIAN = {"GaussianDetector", "DeliveredVarianceDetector"}


@dataclass(frozen=True)
class Decision:
    """An individual decision and its total allocation across all tails."""

    name: str
    tails: int
    level: float

    @property
    def tail_level(self):
        return self.level / self.tails


@dataclass(frozen=True)
class Allocation:
    """A static family with a level shared equally among its named decisions."""

    names: tuple[str, ...]
    tails: int
    level: float


# Keys also describe the literal parts of each registration in the test sources.
ALLOCATIONS = {
    "H2 {} {} {} {} {}": Allocation(
        tuple(
            f"H2 {name} {field} {signal} {offset} {statistic}"
            for name, fields in DRAW_CASES
            for field, signal, offset, statistic in product(
                fields, SIGNALS, OFFSETS, ("mean", "variance")
            )
        ),
        2,
        H2_LEVEL,
    ),
    "H4 {}": Allocation(
        tuple(
            f"H4 {(name, field, signal)}"
            for name, fields in _EXACT_FIELDS
            for field, signal in product(fields, SIGNALS)
        ),
        2,
        2e-4,
    ),
    "H5 analog PIT at two electrons": Allocation(
        ("H5 analog PIT at two electrons",), 2, 5e-5
    ),
    "H8 {} {} {}": Allocation(
        tuple(
            f"H8 {name} {i} {j}"
            for name, _ in _EXACT_FIELDS
            for i, j in combinations_with_replacement(
                range(4 if name in _GAUSSIAN else 2), 2
            )
        ),
        2,
        2.5e-4,
    ),
    "H15-{}": Allocation(tuple(f"H15-{lam}" for lam in FRAME_RATES), 2, 1e-4),
    "Poisson frequencies": Allocation(("Poisson frequencies",), 10, 1e-4),
    "Analog draw mean": Allocation(("Analog draw mean",), 2, 2e-5),
    "Analog draw variance": Allocation(("Analog draw variance",), 2, 2e-5),
    "Fisher score variance": Allocation(("Fisher score variance",), 16, 4e-5),
}
UNSPENT_LEVEL = TOTAL_LEVEL - fsum(row.level for row in ALLOCATIONS.values())


def register(name, *, tails, level):
    """Look up a decision without changing the budget during collection."""
    for row in ALLOCATIONS.values():
        if name in row.names:
            if tails != row.tails or level != row.level / len(row.names):
                raise ValueError(f"mismatched stochastic allocation for {name}")
            return Decision(name, tails, level)
    raise ValueError(f"unknown stochastic decision {name}")


def test_stochastic_error_budget():
    """Sum all decisions, including tests collected in other processes."""
    names = [name for row in ALLOCATIONS.values() for name in row.names]
    assert len(names) == len(set(names))
    assert all(row.tails > 0 and row.level > 0 for row in ALLOCATIONS.values())
    assert fsum(row.level for row in ALLOCATIONS.values()) <= TOTAL_LEVEL


def test_register_validates_each_request():
    """A misspelled generated name or changed per-cell budget must fail."""
    name = "H15-0.01"
    level = 1e-4 / len(FRAME_RATES)
    with pytest.raises(ValueError, match="unknown"):
        register("H15-unknown", tails=2, level=level)
    with pytest.raises(ValueError, match="mismatched"):
        register(name, tails=1, level=level)
    with pytest.raises(ValueError, match="mismatched"):
        register(name, tails=2, level=2 * level)


def _registration_names(arg):
    """Resolve a source literal or family pattern to its allocated names."""
    if isinstance(arg, ast.JoinedStr):
        pattern = "".join(
            part.value if isinstance(part, ast.Constant) else "{}"
            for part in arg.values
        )
        assert pattern in ALLOCATIONS, pattern
        return ALLOCATIONS[pattern].names
    assert isinstance(arg, ast.Constant) and isinstance(arg.value, str), ast.dump(arg)
    assert any(arg.value in row.names for row in ALLOCATIONS.values()), arg.value
    return (arg.value,)


def test_registry_matches_test_sources():
    """Check direct, aliased and qualified registrations without importing callers."""
    used = set()
    registry = Path(__file__)
    for path in registry.parent.rglob("*.py"):
        if path == registry:
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        aliases = {"register"}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[-1] == registry.stem:
                    # Consumers must validate allocations through register().
                    assert all(a.name not in {"*", "ALLOCATIONS"} for a in node.names)
                    aliases.update(
                        a.asname or a.name for a in node.names if a.name == "register"
                    )
        calls = {
            node.func: node for node in ast.walk(tree) if isinstance(node, ast.Call)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr != "ALLOCATIONS", path
            if not (
                (isinstance(node, ast.Name) and node.id in aliases)
                or (isinstance(node, ast.Attribute) and node.attr == "register")
            ):
                continue
            assert node in calls, (path, node.lineno, "indirect registration")
            call = calls[node]
            arg = (
                call.args[0]
                if call.args
                else next(kw.value for kw in call.keywords if kw.arg == "name")
            )
            names = _registration_names(arg)
            assert used.isdisjoint(names), (path, call.lineno, "duplicate allocation")
            used.update(names)
    assert used == {name for row in ALLOCATIONS.values() for name in row.names}
