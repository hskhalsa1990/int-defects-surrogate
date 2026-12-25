"""idpy_rules - configurable flaw-proximity (combination) rules.

The thresholds differ between codes and editions. The preset below is only
an ILLUSTRATION: check the current edition of the code you work to
(ASME XI, BS 7910, API 579 ...) and set k / ref yourself.
"""
from dataclasses import dataclass

REFS = {
    "min_a": lambda aA, cA, aB, cB: min(aA, aB),
    "max_a": lambda aA, cA, aB, cB: max(aA, aB),
    "min_2c": lambda aA, cA, aB, cB: 2 * min(cA, cB),
    "max_2c": lambda aA, cA, aB, cB: 2 * max(cA, cB),
}


@dataclass
class CombinationRule:
    k: float = 0.5
    ref: str = "min_a"
    name: str = "custom"

    def threshold(self, aA, cA, aB, cB):
        return self.k * REFS[self.ref](aA, cA, aB, cB)

    def combine(self, s, aA, cA, aB, cB):
        """True if flaws separated by closest approach s are treated as one."""
        return s <= self.threshold(aA, cA, aB, cB)


PRESETS = {"example_half_depth": CombinationRule(0.5, "min_a", "example_half_depth")}
