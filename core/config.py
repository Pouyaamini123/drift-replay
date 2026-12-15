"""Shared experiment configuration (single source of truth for budgets and seeds)."""
import json
from dataclasses import dataclass, asdict


@dataclass
class Config:
    seed: int = 0
    # Equal budgets for every method with memory (proposal, section 5.2).
    B: int = 1000          # max number of stored samples
    b: int = 32            # gradient evaluations per step (batch size)
    # Base model. lr and alpha are placeholders: tune on validation data only.
    lr: float = 0.05
    alpha: float = 1e-4
    # DSAR memory split (used later, kept here so the budget check is shared).
    Kv: int = 100          # validation buffer
    Kr: int = 500          # short-term memory (FIFO)
    C: int = 4             # max concepts in long-term memory
    m: int = 100           # representatives per concept
    k: int = 10            # gate SGD steps
    mc: int = 2            # max candidate concepts
    lambda_floor: float = 0.05

    def check_budget(self) -> None:
        total = self.Kv + self.Kr + self.C * self.m
        if total != self.B:
            raise ValueError(
                f"Memory budget mismatch: Kv + Kr + C*m = {total}, but B = {self.B}"
            )

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: str = "configs/default.json") -> Config:
    with open(path, "r", encoding="utf-8") as f:
        cfg = Config(**json.load(f))
    cfg.check_budget()
    return cfg
