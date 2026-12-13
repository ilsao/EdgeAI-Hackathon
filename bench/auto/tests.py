from poolio import POOL, freeze, read


def test_plan():
    p = read(POOL / "plan.json")
    h = p.pop("sha")
    assert freeze(p) == h and set(p["order"]) == set(p["meta"])
    for step, n in enumerate((6, 48, 192, 592)):
        assert {k[0] for k in p["order"][:n]} == set("rlq")
    print("Cumulative stage sizes, cohorts, byte integrity OK")


def policy_tests():
    from policy import SIZES, WEIGHT, assess, chunks, pick, promote

    plan = read(POOL / "plan.json")
    seen = set()
    for stage, n in enumerate(SIZES):
        batch = chunks(plan, stage, 3)
        todo = [key for keys, cost in batch for key in keys]
        assert not seen.intersection(todo)
        seen.update(todo)
        assert len(seen) == n
    values = assess(
        [
            {
                "score": [1, 1, 1, 0, 0],
                "key": k,
                "raw": 1800,
                "bytes": 10,
                "peak": 23,
                "extra": 1,
                "shared": 1,
            }
            for k in plan["order"][:6]
        ]
    )
    assert promote(0, {"x": values}) == ["x"] and not promote(3, {"x": values})
    assert not promote(0, {"x": {**values, "min_ratio": 174.99}})
    q = [{"category": k, "created": 0, "cost": 1} for k in WEIGHT]
    spent = dict.fromkeys(WEIGHT, 0)
    for _ in range(16):
        selected = pick(q, spent, 1, False)
        spent[selected["category"]] += 1
    assert spent == WEIGHT
    assert pick(q[:1], spent, 1, False) == q[0]
    print("Plan, accounting, elimination, weighted lending OK")


if __name__ == "__main__":
    test_plan()
    policy_tests()
