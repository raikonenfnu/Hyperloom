#!/usr/bin/env bash
# Drive this forge-loop task (TLX FP8 paged attention prefill) end to end.
#
# forge-loop git-inits its workspace and edits the kernel IN PLACE, so this
# script copies the task out of the packaged example tree into a scratch workspace
# first (keeping the repo tree clean) — the isolate-then-run pattern any
# forge-loop caller should follow.
#
# Usage:
#   ./run_example.sh [WORKSPACE_DIR]
#
# Environment overrides (all optional):
#   GPU_TARGET   gfx arch (default: autodetect via rocminfo, else gfx950)
#   MAX_HOURS    wall-clock budget in hours            (default: 2.0 — see below)
#   LANES        concurrent Implementer lanes per round (default: 1 — see below)
#   FORGE_MODEL  model name served by your gateway     (default: forge default)
#
# Prerequisites:
#   * Hyperloom installed so `kernelforge` is on PATH (pip install -e .)
#   * A gfx950 (CDNA4) GPU with torch + a TLX-capable Triton (fbtriton, or
#     Triton with the triton-utlx plugin); TLX must import:
#     python -c "import triton.language.extra.tlx"
#   * Claude auth configured: ANTHROPIC_BASE_URL + ANTHROPIC_AUTH_TOKEN, or
#     CLAUDE_CODE_OAUTH_TOKEN for subscription billing
set -euo pipefail

EXAMPLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="${1:-/tmp/forge_loop_tlx_paged_attention_fp8_prefill_forge_loop_$(date +%s)}"

detect_arch() {
  if command -v rocminfo >/dev/null 2>&1; then
    rocminfo 2>/dev/null | grep -oim1 'gfx[0-9a-f]\+' | tr '[:upper:]' '[:lower:]' || true
  fi
}
GPU_TARGET="${GPU_TARGET:-$(detect_arch)}"
GPU_TARGET="${GPU_TARGET:-gfx950}"
# 2.0, not the 1.0 minimum. The loop holds a 30-minute finalize reserve back, so
# a 1.0h budget leaves a 30-minute iteration window -- and a round is admitted
# only when what remains also covers one session plus the measurement, about
# 22 minutes, after the Analysis that precedes the first round. 2.0 leaves a
# 90-minute window and still keeps Analysis static-only, which switches to
# profiling above 2.0.
MAX_HOURS="${MAX_HOURS:-2.0}"
# One lane, not the default 3. This task has a single obvious axis, so there is
# little for the Analysis to divide among lanes, and lanes share the one GPU:
# each extra session waits for the others' measurements. Raise it here with
# LANES if you want to watch a round of several lanes and its merge instead.
LANES="${LANES:-1}"

if ! command -v kernelforge >/dev/null 2>&1; then
  echo "error: 'kernelforge' not found on PATH. Install Hyperloom first:" >&2
  echo "         pip install -e /path/to/Hyperloom" >&2
  exit 1
fi

# TLX preflight. TLX comes from the fbtriton fork or from the triton-utlx plugin,
# and the two can export different names. Fail here rather than deep into a
# campaign. This is the same probe the knowledge base tells the agent to run.
echo "==> TLX preflight"
python3 - <<'PY' || { echo "error: TLX is unavailable on this interpreter." >&2; exit 1; }
import triton
import triton.language.extra.tlx as tlx
print(f"    triton {triton.__version__}")
need = ("local_alloc", "async_load", "async_load_commit_group", "async_load_wait_group", "warp_pipeline_stage")
missing = [n for n in need if not hasattr(tlx, n)]
print(f"    missing tlx names: {missing or 'none'}")
PY

echo "==> Preparing scratch workspace: $WORKSPACE"
mkdir -p "$WORKSPACE"
cp "$EXAMPLE_DIR/paged_attention_kernel.py" "$WORKSPACE/"
cp "$EXAMPLE_DIR/driver.py" "$WORKSPACE/"
cp "$EXAMPLE_DIR/graph_harness.py" "$WORKSPACE/"   # measurement harness (protected)
cp "$EXAMPLE_DIR/program.md" "$WORKSPACE/"

# forge-loop's keep/revert relies on git; give it a repo with an initial commit.
# Build artifacts and the loop's own outputs stay untracked so a revert never
# fails on a dirtied tree.
cd "$WORKSPACE"
if [ ! -d .git ]; then
  git init -q
  git config user.email "forge-example@local"
  git config user.name "forge-example"
fi
cat > .gitignore <<'EOF'
__pycache__/
*.pyc
*.log
build/
forge_experiments/
EOF
git add -A
git commit -q -m "forge example: initial workspace" || true

# Two genuinely environmental vars (not forge config): IS_SANDBOX is required by
# the claude CLI under root; PYTHONUNBUFFERED makes the stream flush promptly.
export IS_SANDBOX="${IS_SANDBOX:-1}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

MODEL_ARGS=()
if [ -n "${FORGE_MODEL:-}" ]; then
  MODEL_ARGS+=(--model "$FORGE_MODEL")
fi

echo "==> Launching forge-loop (gpu=$GPU_TARGET, max_hours=$MAX_HOURS)"
kernelforge forge-loop \
  --kernel "$WORKSPACE/paged_attention_kernel.py" \
  --driver "$WORKSPACE/driver.py" \
  --workspace "$WORKSPACE" \
  --experiments-dir "$WORKSPACE/forge_experiments" \
  --result-json "$WORKSPACE/forge_experiments/forge_result.json" \
  --program-md-file "$WORKSPACE/program.md" \
  --kernel-backend tlx \
  --gpu-target "$GPU_TARGET" \
  --snr-threshold 30.0 \
  --max-hours "$MAX_HOURS" \
  --lanes "$LANES" \
  --git-branch forge-optimize \
  --target-functions "gemm,_gemm_kernel" \
  "${MODEL_ARGS[@]}"

echo "==> Done. Best kernel is checked out in: $WORKSPACE/paged_attention_kernel.py"
echo "    Iteration archive + profiles: $WORKSPACE/forge_experiments/"
echo "    Machine-readable result:      $WORKSPACE/forge_experiments/forge_result.json"
