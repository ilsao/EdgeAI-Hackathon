"""Collect complete panel summaries within the existing allocation."""

import sys
import time

import pooldev
from shared185 import f


def ready(stage, jobs):
    start = time.monotonic()
    for i in range(16):
        p = pooldev.result(stage, jobs.split(",")[i // 8], i)
        while not p.exists():
            if time.monotonic() - start > 220:
                raise TimeoutError(p)
            time.sleep(3)
    time.sleep(1)


if __name__ == "__main__":
    jobs = sys.argv[1]
    if sys.argv[2] == "run":
        if not f.shard:
            import wide

            ready("prefix", jobs)
            wide.summarize("prefix", jobs)
        from correct import variants

        pooldev.run("split", 15, variants)
    if not f.shard and sys.argv[2] == "report":
        for stage in sys.argv[3:]:
            ready(stage, jobs)
            pooldev.summarize(stage, jobs)
