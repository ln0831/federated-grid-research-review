"""Documented IEEE 69-bus normally-open tie-line extension.

The electrical data and one-based bus numbering follow Table A1 in:
W. Meng et al., "Dynamic Optimal Power Flow of Active Distribution
Network Based on LSOCR and Its Application Scenarios," Electronics,
vol. 12, no. 7, 1530, 2023, doi:10.3390/electronics12071530.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Dict, List, Tuple

import pandapower as pp

from topology_utils import build_branch_exchange_candidates


SOURCE_CITATION = "Meng et al., Electronics 12(7):1530, 2023, doi:10.3390/electronics12071530, Table A1"
SOURCE_ID = "meng2023_electronics_table_a1"

_TIE_ROWS: Tuple[Dict[str, object], ...] = (
    {"source_branch": 69, "source_from_bus": 11, "source_to_bus": 43, "r_ohm_per_km": 0.5, "x_ohm_per_km": 0.5},
    {"source_branch": 70, "source_from_bus": 13, "source_to_bus": 21, "r_ohm_per_km": 0.5, "x_ohm_per_km": 0.5},
    {"source_branch": 71, "source_from_bus": 15, "source_to_bus": 46, "r_ohm_per_km": 1.0, "x_ohm_per_km": 1.0},
    {"source_branch": 72, "source_from_bus": 50, "source_to_bus": 59, "r_ohm_per_km": 2.0, "x_ohm_per_km": 2.0},
    {"source_branch": 73, "source_from_bus": 27, "source_to_bus": 65, "r_ohm_per_km": 1.0, "x_ohm_per_km": 1.0},
)


def build_case69_tie_catalog() -> List[Dict[str, object]]:
    rows = deepcopy(list(_TIE_ROWS))
    for row in rows:
        row["tie_id"] = (
            f"NO_{int(row['source_from_bus'])}_{int(row['source_to_bus'])}"
        )
        row["source_citation"] = SOURCE_CITATION
        row["source_id"] = SOURCE_ID
        row["source_bus_numbering"] = "one_based"
        row["from_bus"] = int(row["source_from_bus"]) - 1
        row["to_bus"] = int(row["source_to_bus"]) - 1
    return rows


def attach_case69_ties(net) -> List[int]:
    tie_indices: List[int] = []
    for row in build_case69_tie_catalog():
        tie_idx = pp.create_line_from_parameters(
            net,
            from_bus=int(row["from_bus"]),
            to_bus=int(row["to_bus"]),
            length_km=1.0,
            r_ohm_per_km=float(row["r_ohm_per_km"]),
            x_ohm_per_km=float(row["x_ohm_per_km"]),
            c_nf_per_km=0.0,
            max_i_ka=1.0,
            name=f"RECONFIG_TIE_{int(row['source_branch'])}",
        )
        net.line.at[int(tie_idx), "in_service"] = False
        tie_indices.append(int(tie_idx))
    return tie_indices


def build_case69_reconfig_candidates(net, tie_line_indices) -> List[Dict[str, object]]:
    return build_branch_exchange_candidates(
        net,
        tie_line_indices,
        case_label="case69",
        source_id=SOURCE_ID,
    )
