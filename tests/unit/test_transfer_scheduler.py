from moegambit.policy.transfer import balance, Route
from moegambit.state.catalog import StateSource, StateSourceKind as K
from moegambit.state.version import StateVersion


def test_parallel_lanes_and_version_guard():
    a, b = [StateSource(K.PEER, StateVersion(5), name) for name in "ab"]
    old = StateSource(K.CHECKPOINT, StateVersion(4), "fast")
    fixed = {str(i): a for i in range(4)}
    inventory = {k: (old, b, a) for k in fixed}
    def cost(key, src):
        assert src is not old
        return Route(src.locator, 10, 5)
    plan, evidence = balance(fixed, inventory, cost)
    assert list(plan.values()).count(b) == 2
    assert evidence["fixed_estimate_us"] == 30
    assert evidence["selected_estimate_us"] == 20
    assert balance(fixed, inventory, lambda k,s: Route("nic", 10, 5))[0] == fixed
    assert balance(fixed, inventory, lambda k,s: None)[0] == fixed
    assert balance(fixed, inventory, lambda k,s: Route("nic", 0, float("nan")))[0] == fixed


def test_greedy_regression_keeps_fixed_plan():
    a, b = [StateSource(K.PEER, StateVersion(5), name) for name in "ab"]
    fixed = dict(x=a, y=a)
    inventory = dict(x=(a,b), y=(a,b))
    def cost(key, src):
        return Route("shared", 10 if src is a else 0, 1 if src is a else 9)
    assert balance(fixed, inventory, cost)[0] == fixed
