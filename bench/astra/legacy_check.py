"""Validate the existing 640-case loader and dependencies in an isolated process."""
def run(task,model,tok):
    import subprocess,sys
    subprocess.run([sys.executable,"-B",__file__,task["tag"]],check=True)

if __name__=="__main__":
    import os,sys
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import legacy
    from config import read,save
    names=list(read(Path(__file__).with_name("blind-lock.json")))
    spec=dict(tag=sys.argv[1],parts=16,names=names,kind="train",legacy=True)
    lock=legacy.identity(spec)
    plan=legacy.plan()
    rank=int(os.environ["SLURM_ARRAY_TASK_ID"])
    rows=[r for r in plan if r["shard"]==rank]
    with TemporaryDirectory(dir=os.environ["SCRATCH_EVAL"]) as tmp:
        os.environ["SCRATCH_EVAL"]=tmp
        legacy.prepare(rows,rank,Path(tmp))
    save(legacy.ROOT/spec["tag"]/"summary.json",dict(files=lock["files"],plan=lock["plan"],part=rank,count=len(rows)))
