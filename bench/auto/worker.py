"""Lease consumer. Job-specific writes, a hot model for dev and isolated validation."""

import gc
import os
import threading
import time
import traceback

from poolio import POOL, RANK, beat, make_dirs, read, write


def main():
    make_dirs()
    state = ["", "starting"]
    stop = threading.Event()

    def heartbeat():
        while not stop.is_set():
            beat(RANK, *state)
            stop.wait(5)

    threading.Thread(target=heartbeat, daemon=True).start()
    from evalpool import Evaluator

    evaluator = None
    current = POOL / "tasks" / f"{RANK}.json"
    batch = os.environ["SLURM_JOB_ID"] + "-" + os.environ["KV_SEQUENCE"]
    try:
        while not (POOL / ("stop-" + batch)).exists():
            if not current.is_file():
                time.sleep(0.45)
                continue
            task = read(current)
            lease = task["lease"]
            out = POOL / "results" / (lease + ".json")
            if task["batch"] != batch or out.exists():
                time.sleep(0.45)
                continue
            state[:] = [lease, "running"]
            start = time.time()
            result = {"lease": lease, "id": task["id"], "worker": RANK}
            try:
                if task["stage"] >= 4:
                    import torch

                    evaluator = None
                    gc.collect()
                    torch.cuda.empty_cache()
                    from formal import execute

                    result["rows"] = execute(task)
                else:
                    if evaluator is None:
                        evaluator = Evaluator()
                    result["rows"] = evaluator.evaluate(task)
            except Exception:  # noqa: BLE001
                result["error"] = traceback.format_exc()[-2400:]
                print(result["error"], flush=True)
                evaluator = None
                gc.collect()
            result["seconds"] = time.time() - start
            write(out, result)
            print(
                task["id"],
                "seconds",
                round(result["seconds"], 2),
                "failed" if "error" in result else "ok",
                flush=True,
            )
            state[:] = ["", "ready"]
    finally:
        stop.set()


if __name__ == "__main__":
    main()
