#!/bin/bash
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
py="/work/$USER/edgeai-kv/env/bin/python"
export KV_WORK="/work/$USER/edgeai-kv" PYTHONDONTWRITEBYTECODE=1
"$py" -B bench/auto/tests.py
"$py" -B bench/auto/submit.py bench/auto/control baseline205 confirm --control
"$py" -B bench/auto/submit.py /home/asciibase64/.codex/worktrees/kv-auto-a/EdgeAI-Hackathon/bench/auto/agents/a a205 exploit --expected 0.35 --sigma 0.6 --novelty 0.25
"$py" -B bench/auto/submit.py /home/asciibase64/.codex/worktrees/kv-auto-b/EdgeAI-Hackathon/bench/auto/agents/b b205 explore --expected 0.18 --sigma 0.9 --novelty 0.75
"$py" -B bench/auto/submit.py /home/asciibase64/.codex/worktrees/kv-auto-c/EdgeAI-Hackathon/bench/auto/agents/c c205 risk --expected 0.1 --sigma 1.2 --novelty 1

