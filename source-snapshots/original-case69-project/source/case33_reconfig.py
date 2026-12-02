"""IEEE 33-bus branch-exchange catalog derived from pandapower case33bw."""

from __future__ import annotations

from typing import Dict, List

from topology_utils import build_branch_exchange_candidates


SOURCE_ID = "pandapower_case33bw"


def build_case33_reconfig_candidates(net) -> List[Dict[str, object]]:
    if "in_service" not in net.line.columns:
        raise ValueError("case33 line table must expose in_service flags")
    tie_indices = [
        int(idx)
        for idx, value in net.line["in_service"].items()
        if not bool(value)
    ]
    return build_branch_exchange_candidates(
        net,
        tie_indices,
        case_label="case33",
        source_id=SOURCE_ID,
    )
