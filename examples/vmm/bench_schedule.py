"""CPU transport simulator. Measures planner time, not GPU recovery time."""
import json
import statistics
import time
from moegambit.policy.transfer import Route, balance
from moegambit.state.catalog import StateSource, StateSourceKind as K
from moegambit.state.version import StateVersion

for lanes in (1, 2, 4, 8):
    peers = [StateSource(K.PEER, StateVersion(10), str(i)) for i in range(8)]
    fixed = {str(i): peers[0] for i in range(512)}
    inventory = {k: peers for k in fixed}

    def route(k, src):
        return Route(str(int(src.locator) % lanes), 100, 50 + int(k) % 8 * 10)

    samples = []
    for _ in range(11):
        start = time.perf_counter_ns()
        _, evidence = balance(fixed, inventory, route)
        samples.append((time.perf_counter_ns() - start)/1000)
    print(json.dumps(dict(lanes=lanes, planner_median_us=statistics.median(samples[1:]),
                          **evidence)))
