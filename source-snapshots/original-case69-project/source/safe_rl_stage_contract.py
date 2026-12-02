"""Canonical Safe RL stage names shared by the formal pipeline."""

from __future__ import annotations

from typing import Final


SAFE_RL_STAGE_BASELINE: Final = "baseline"
SAFE_RL_STAGE_COST_CRITIC_ONLY: Final = "cost_critic_only"
SAFE_RL_STAGE_LAGRANGIAN_CONSTRAINED: Final = "lagrangian_constrained"

CANONICAL_SAFE_RL_STAGES: Final = frozenset(
    {
        SAFE_RL_STAGE_BASELINE,
        SAFE_RL_STAGE_COST_CRITIC_ONLY,
        SAFE_RL_STAGE_LAGRANGIAN_CONSTRAINED,
    }
)
LEGACY_SAFE_RL_STAGE_ALIASES: Final = {
    "": SAFE_RL_STAGE_BASELINE,
}
FORMAL_CELL_SAFE_RL_STAGES: Final = {
    "A": SAFE_RL_STAGE_BASELINE,
    "B": SAFE_RL_STAGE_COST_CRITIC_ONLY,
    "C": SAFE_RL_STAGE_LAGRANGIAN_CONSTRAINED,
}


def canonical_safe_rl_stage(
    value: object,
    *,
    allow_legacy_aliases: bool = False,
) -> str:
    stage = "" if value is None else str(value).strip()
    if stage in CANONICAL_SAFE_RL_STAGES:
        return stage
    if allow_legacy_aliases and stage in LEGACY_SAFE_RL_STAGE_ALIASES:
        return LEGACY_SAFE_RL_STAGE_ALIASES[stage]
    raise ValueError(
        f"expected canonical Safe RL stage, received {stage!r}; "
        f"allowed={sorted(CANONICAL_SAFE_RL_STAGES)}"
    )


def safe_rl_stage_for_cell(cell: object) -> str:
    selected = str(cell).strip().upper()
    try:
        return FORMAL_CELL_SAFE_RL_STAGES[selected]
    except KeyError as exc:
        raise ValueError(f"unknown formal cell for Safe RL stage: {selected!r}") from exc


def safe_rl_stage_enables_cost_learning(stage: object) -> bool:
    selected = canonical_safe_rl_stage(stage)
    return selected != SAFE_RL_STAGE_BASELINE


def validate_stage_enabled_pair(*, stage: object, enabled: bool) -> str:
    selected = canonical_safe_rl_stage(stage, allow_legacy_aliases=True)
    expected = safe_rl_stage_enables_cost_learning(selected)
    if bool(enabled) is not expected:
        raise ValueError(
            f"safe_rl_enabled={bool(enabled)} is inconsistent with stage={selected!r}"
        )
    return selected


__all__ = [
    "CANONICAL_SAFE_RL_STAGES",
    "FORMAL_CELL_SAFE_RL_STAGES",
    "LEGACY_SAFE_RL_STAGE_ALIASES",
    "SAFE_RL_STAGE_BASELINE",
    "SAFE_RL_STAGE_COST_CRITIC_ONLY",
    "SAFE_RL_STAGE_LAGRANGIAN_CONSTRAINED",
    "canonical_safe_rl_stage",
    "safe_rl_stage_enables_cost_learning",
    "safe_rl_stage_for_cell",
    "validate_stage_enabled_pair",
]
