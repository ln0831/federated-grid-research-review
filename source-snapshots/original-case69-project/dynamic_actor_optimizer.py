from __future__ import annotations

from dynamic_actor_federation import SHARED_ACTOR_KEYS


def selective_reset_actor_adam_state(
    *,
    actors,
    actor_optimizers,
    changed_keys_by_agent,
) -> list[dict[str, object]]:
    if not (
        len(actors) == len(actor_optimizers) == len(changed_keys_by_agent)
    ):
        raise ValueError("actor, optimizer, and change-set counts must match")
    allowed = set(SHARED_ACTOR_KEYS)
    events = []
    for index, (actor, optimizer, changed_keys) in enumerate(
        zip(actors, actor_optimizers, changed_keys_by_agent)
    ):
        requested = list(changed_keys)
        if len(requested) != len(set(requested)):
            raise ValueError("changed_keys must be unique")
        unknown = sorted(set(requested) - allowed)
        if unknown:
            raise ValueError(
                f"optimizer reset requested outside shared manifest: {unknown}"
            )
        named_parameters = dict(actor.named_parameters())
        reset_keys = []
        for key in SHARED_ACTOR_KEYS:
            if key not in requested:
                continue
            parameter = named_parameters.get(key)
            if parameter is None:
                raise ValueError(f"actor parameter missing: {key}")
            optimizer.state.pop(parameter, None)
            reset_keys.append(key)
        events.append(
            {
                "agent_index": index,
                "reset_keys": reset_keys,
                "preserved_shared_keys": [
                    key for key in SHARED_ACTOR_KEYS if key not in reset_keys
                ],
                "local_optimizer_state_preserved": True,
            }
        )
    return events

