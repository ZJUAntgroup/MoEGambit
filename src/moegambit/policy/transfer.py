"""Schedule verified equivalent sources using a coordinator-local cost snapshot."""
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from ..state.catalog import StateSourceKind as K


@dataclass(frozen=True)
class Route:
    # Routes sharing a NIC, storage device or serialized reader share a lane.
    lane: str
    setup_us: float
    transfer_us: float


def balance(selected, inventory, measure):
    """Charge setup once per locator and transfer once per identity.

    measure(key, source) returns a Route or None. A partial snapshot disables
    optimization for this epoch. Version and checkpoint membership are fixed.
    """
    options = {}
    locators = {}
    for key, original in sorted(selected.items()):
        rows = []
        for src in inventory[key]:
            if src.version != original.version or (src.kind is K.CHECKPOINT) != (original.kind is K.CHECKPOINT):
                continue
            route = measure(key, src)
            if (not isinstance(route, Route) or not route.lane or not src.locator
                    or not all(isfinite(x) and x >= 0 for x in (route.setup_us, route.transfer_us))):
                return selected, {"schedule": "incomplete_profile"}
            signature = route.lane, route.setup_us
            if locators.setdefault(src.locator, signature) != signature:
                return selected, {"schedule": "inconsistent_profile"}
            rows.append((src, route))
        if not any(src is original for src, _ in rows):
            return selected, {"schedule": "missing_original"}
        options[key] = rows

    def simulate(greedy):
        loads, opened, output = defaultdict(float), set(), {}
        for key in sorted(options, key=lambda k: (
                len(options[k]), -min(r.transfer_us for _, r in options[k]), k)):
            def score(row):
                src, route = row
                end = loads[route.lane] + route.transfer_us
                if src.locator not in opened:
                    end += route.setup_us
                return end, src is not selected[key], src.kind.value, src.locator

            row = min(options[key], key=score) if greedy else next(
                item for item in options[key] if item[0] is selected[key])
            src, route = row
            loads[route.lane] = score(row)[0]
            opened.add(src.locator)
            output[key] = src
        return output, max(loads.values(), default=0)

    _, baseline = simulate(False)
    candidate, predicted = simulate(True)
    use = predicted < baseline
    return (candidate if use else selected), {
        "schedule": "balanced" if use else "fixed",
        "fixed_estimate_us": baseline, "selected_estimate_us": min(predicted, baseline),
        "changed_sources": sum(use and candidate[k] is not v for k, v in selected.items()),
    }
