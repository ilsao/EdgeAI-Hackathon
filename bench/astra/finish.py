"""Trigger a single summary when every assigned development shard has returned."""
from pathlib import Path
from dispatch import POOL

def complete(task,model,tok):
    tag=task["tag"]
    markers=POOL/"results"/tag/"shards"
    markers.mkdir(exist_ok=True)
    (markers/str(task["part"])).touch()
    if any(not (markers/str(i)).exists() for i in range(task["parts"])):
        return
    try:
        (markers/"summary").mkdir()
    except FileExistsError:
        return
    import importlib
    if task["kind"]=="screen":
        import summary
        importlib.reload(summary).run(dict(runs=[tag]),model,tok)
    elif task.get("choice_mode")=="screen":
        import choices
        choices.summarize(tag)
    elif "choice_mode" not in task:
        import stats
        importlib.reload(stats).run(dict(op="english",runs=[tag]),model,tok)
