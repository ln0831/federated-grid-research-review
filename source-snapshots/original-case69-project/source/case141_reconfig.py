"""Curated case141 branch-exchange candidates for connected reconfiguration.

These candidates are defined on the current `case141_loader.py` radial topology.
Bus indices follow the pandapower internal zero-based convention used elsewhere
in this repository.
"""

from __future__ import annotations

from typing import Dict, List


CASE141_RECONFIG_CANDIDATES: List[Dict] = [
    {
        "candidate_id": "rc01",
        "tie_from_bus": 79,
        "tie_to_bus": 82,
        "open_line_idx": 39,
        "r_ohm_per_km": 0.0410,
        "x_ohm_per_km": 0.01855,
        "path_hops": 8,
    },
    {
        "candidate_id": "rc02",
        "tie_from_bus": 132,
        "tie_to_bus": 136,
        "open_line_idx": 123,
        "r_ohm_per_km": 0.05230,
        "x_ohm_per_km": 0.03705,
        "path_hops": 8,
    },
    {
        "candidate_id": "rc03",
        "tie_from_bus": 131,
        "tie_to_bus": 136,
        "open_line_idx": 123,
        "r_ohm_per_km": 0.04300,
        "x_ohm_per_km": 0.03045,
        "path_hops": 8,
    },
    {
        "candidate_id": "rc04",
        "tie_from_bus": 99,
        "tie_to_bus": 106,
        "open_line_idx": 59,
        "r_ohm_per_km": 0.03070,
        "x_ohm_per_km": 0.03405,
        "path_hops": 8,
    },
    {
        "candidate_id": "rc05",
        "tie_from_bus": 105,
        "tie_to_bus": 108,
        "open_line_idx": 106,
        "r_ohm_per_km": 0.03835,
        "x_ohm_per_km": 0.02385,
        "path_hops": 10,
    },
    {
        "candidate_id": "rc06",
        "tie_from_bus": 104,
        "tie_to_bus": 108,
        "open_line_idx": 106,
        "r_ohm_per_km": 0.05150,
        "x_ohm_per_km": 0.02670,
        "path_hops": 10,
    },
    {
        "candidate_id": "rc07",
        "tie_from_bus": 68,
        "tie_to_bus": 76,
        "open_line_idx": 94,
        "r_ohm_per_km": 0.03855,
        "x_ohm_per_km": 0.02735,
        "path_hops": 10,
    },
    {
        "candidate_id": "rc08",
        "tie_from_bus": 61,
        "tie_to_bus": 76,
        "open_line_idx": 94,
        "r_ohm_per_km": 0.04080,
        "x_ohm_per_km": 0.02895,
        "path_hops": 10,
    },
    {
        "candidate_id": "rc09",
        "tie_from_bus": 97,
        "tie_to_bus": 112,
        "open_line_idx": 51,
        "r_ohm_per_km": 0.05780,
        "x_ohm_per_km": 0.04090,
        "path_hops": 10,
    },
    {
        "candidate_id": "rc10",
        "tie_from_bus": 58,
        "tie_to_bus": 79,
        "open_line_idx": 94,
        "r_ohm_per_km": 0.05395,
        "x_ohm_per_km": 0.03525,
        "path_hops": 12,
    },
    {
        "candidate_id": "rc11",
        "tie_from_bus": 58,
        "tie_to_bus": 82,
        "open_line_idx": 94,
        "r_ohm_per_km": 0.04980,
        "x_ohm_per_km": 0.03525,
        "path_hops": 12,
    },
    {
        "candidate_id": "rc12",
        "tie_from_bus": 115,
        "tie_to_bus": 116,
        "open_line_idx": 119,
        "r_ohm_per_km": 0.05060,
        "x_ohm_per_km": 0.03660,
        "path_hops": 5,
    },
]


def build_case141_reconfig_candidates() -> List[Dict]:
    """Return a copy of the curated branch-exchange catalog."""
    return [dict(row) for row in CASE141_RECONFIG_CANDIDATES]
