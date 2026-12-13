#!/usr/bin/env bash
# Step 1 on a freshly rented machine, BEFORE installing anything: is this machine usable?
# Runs on the GPU machine, from /workspace/script. Changes nothing unless --clean is given.
# Exit 0 = OK, 1 = a hard problem (do not use this machine: destroy it and rent another).
#
#   bash scripts/gpu_check.sh            # report only
#   bash scripts/gpu_check.sh --clean    # also stop leftover python/vllm processes holding the GPU
#   NEED_GB_GPU=20 bash scripts/gpu_check.sh   # e.g. a 24 GB card for a small-model rehearsal
#
# Adapted from the agentic project's gpu_check.sh. Difference: run folders (runs/) are NEVER moved, because a run is
# continued in place after a crash; they are only listed.
set -u
ROOT=${T2S_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}   # /workspace (holds script/ and dataset/)
# Thresholds: env var > configs/base.yaml ops.gpu_check (if Python + PyYAML are already there) > built-in fallback.
read -r C_GPU C_DISK C_CUDA C_UTIL C_RAM C_CPU < <(python3 -c 'import sys, yaml
g = yaml.safe_load(open(sys.argv[1]))["ops"]["gpu_check"]
print(g["need_gb_gpu"], g["need_gb_disk"], g["need_cuda"], g["max_util_pct"], g["min_ram_gb"], g["min_cpus"])' \
  "$(dirname "$0")/../configs/base.yaml" 2>/dev/null || echo "40 60 13.0 10 24 8")
NEED_GB_GPU=${NEED_GB_GPU:-$C_GPU}     # free GPU memory needed (48 GB card for the 4B run; 20 for a 24 GB rehearsal)
NEED_GB_DISK=${NEED_GB_DISK:-$C_DISK}  # model cache ~10 GB, Arm 1 merged ~9 GB, checkpoints, vLLM
NEED_CUDA=${NEED_CUDA:-$C_CUDA}        # CUDA version the driver must support (current vLLM/PyTorch wheels need it)
fail=0
ok()   { echo "  OK    $*"; }
warn() { echo "  WARN  $*"; }
bad()  { echo "  FAIL  $*"; fail=1; }

echo "== GPU"
if ! command -v nvidia-smi >/dev/null; then bad "nvidia-smi not found: no NVIDIA driver"; exit 1; fi
n=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
[ "$n" -ge 1 ] && ok "$n GPU(s): $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" || bad "no GPU visible"
total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
free_gb=$(( (total - used) / 1024 ))
[ "$free_gb" -ge "$NEED_GB_GPU" ] && ok "GPU memory free: ${free_gb} GB of $((total / 1024)) GB" \
                                   || bad "GPU memory free: ${free_gb} GB (need ${NEED_GB_GPU}); a smaller card or something else is using it"
[ "$util" -le "$C_UTIL" ] && ok "GPU utilisation: ${util}%" || warn "GPU utilisation: ${util}% (another job may be running)"
nvidia-smi --query-gpu=driver_version,compute_cap --format=csv,noheader | head -1 | sed 's/^/  INFO  driver, compute capability: /'
# Ask the driver itself (works whatever nvidia-smi prints); fall back to the nvidia-smi header.
cuda=$(python3 -c 'import ctypes; v = ctypes.c_int(); ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(v)); print(f"{v.value // 1000}.{v.value % 1000 // 10}")' 2>/dev/null) \
  || cuda=$(nvidia-smi | grep -oE 'CUDA[^0-9]{0,20}[0-9]+\.[0-9]+' | grep -oE '[0-9]+\.[0-9]+$' | head -1)
if [ -n "$cuda" ] && [ "$(printf '%s\n%s\n' "$NEED_CUDA" "$cuda" | sort -V | head -1)" = "$NEED_CUDA" ]; then
  ok "driver supports CUDA $cuda (need >= $NEED_CUDA)"
else
  bad "driver supports only CUDA ${cuda:-?} (need >= $NEED_CUDA): PyTorch will not start. Rent a machine with a newer driver (Vast filter: cuda_vers>=$NEED_CUDA)"
fi
cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | cut -d. -f1)
[ "${cc:-0}" -ge 8 ] && ok "compute capability ${cc}.x: bf16 supported" || bad "compute capability ${cc:-?}: no bf16 (need an Ampere or newer GPU)"

echo "== Processes on the GPU"
procs=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null)
if [ -z "$procs" ]; then ok "none"; else
  echo "$procs" | sed 's/^/  INFO  /'
  if [ "${1:-}" = "--clean" ]; then
    for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
      if ps -p "$pid" -o comm= 2>/dev/null | grep -Eiq 'python|vllm'; then kill "$pid" && echo "  CLEAN stopped pid $pid"; fi
    done
    sleep 5
  else
    warn "processes found; re-run with --clean to stop leftover python/vllm processes"
  fi
fi

echo "== Disk, memory, network"
disk=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)
[ "$disk" -ge "$NEED_GB_DISK" ] && ok "disk free at $ROOT: ${disk} GB" || bad "disk free at $ROOT: ${disk} GB (need ${NEED_GB_DISK})"
ram=$(free -g | awk '/Mem:/ {print $7}')
[ "$ram" -ge "$C_RAM" ] && ok "RAM available: ${ram} GB" || warn "RAM available: ${ram} GB (32+ recommended: merging the 4B model)"
cpus=$(nproc)
[ "$cpus" -ge "$C_CPU" ] && ok "CPU cores: $cpus" || warn "CPU cores: $cpus (${C_CPU}+ recommended: SQL rewards run on the CPU)"
curl -sS -m 10 -o /dev/null https://huggingface.co && ok "internet: huggingface.co reachable (models)" || bad "huggingface.co not reachable"
curl -sS -m 10 -o /dev/null https://pypi.org/simple/pip/ && ok "internet: pypi.org reachable (installs)" || bad "pypi.org not reachable"

echo "== Code, data, runs"
[ -f "$ROOT/script/scripts/pipeline.sh" ] && ok "code at $ROOT/script" || bad "no $ROOT/script/scripts/pipeline.sh: clone or upload first"
if git -C "$ROOT/script" rev-parse HEAD >/dev/null 2>&1; then
  c=$(git -C "$ROOT/script" rev-parse --short HEAD)
  if [ -n "$(git -C "$ROOT/script" status --porcelain --untracked-files=no)" ]; then
    warn "code at commit $c has UNCOMMITTED changes: results would not map to a commit (commit and push first)"
  else ok "code at commit $c, no uncommitted changes"; fi
else warn "code is not a git checkout: results will record a code hash but no commit"; fi
[ -f "$ROOT/dataset/combined/check_dataset.py" ] && ok "data at $ROOT/dataset/combined" || bad "no $ROOT/dataset/combined: upload and unzip first"
if ls -d "$ROOT"/script/runs/*/ >/dev/null 2>&1; then
  for k in real sample; do
    [ -f "$ROOT/script/runs/CURRENT_$k" ] && echo "  INFO  current $k run: $(cat "$ROOT/script/runs/CURRENT_$k") (continued in place; never moved)"
  done
else ok "no earlier runs here"; fi

echo
[ "$fail" = 0 ] && echo "GPU CHECK: OK (next: bash scripts/pipeline.sh setup)" || echo "GPU CHECK: FAIL (do not use this machine; destroy it and rent another)"
exit "$fail"
