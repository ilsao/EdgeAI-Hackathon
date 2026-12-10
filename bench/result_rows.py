import json

from common import WORK


def load(run, variant, ids):
    rows = {}
    for shard in range(8):
        for row in json.loads((WORK / run / str(shard) / "results.json").read_text()):
            if row["variant"] == variant:
                assert row["id"] not in rows
                rows[row["id"]] = row
    assert set(rows) == ids and len(ids) == 100
    return rows
