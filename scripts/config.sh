#!/usr/bin/env bash
# Shared by the native launcher and the container entry point.
set -euo pipefail
umask 022
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$ROOT"
if [[ -f scripts/local.sh ]]; then source scripts/local.sh; fi
: "${MODEL_DIR:=$HOME/models/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw}"
: "${HOST:=127.0.0.1}" "${PORT:=8000}" "${API_KEY:=}"
: "${FITQ_PROFILE:=default}"
: "${TF_DSV41_MHC_A2:=0}"
: "${TF_DSV41_MHC_UNTILED:=0}"
: "${CONCURRENT_DRAFT:=1}" "${WKV_COMPACT:=1}" "${EDIT_LEARNER:=1}" "${DRAFT_DEPTH:=7}"
: "${DRAFT_1AG:=1}" "${ROWS_CAP:=16}"
: "${CONTEXT:=524288}"
: "${TOP_K:=0}" "${TOP_P:=1.0}" "${GUMBEL_DIRECT:=1}" "${MAX_TOKENS:=262144}" "${SESSION_RAM_MIB:=8192}"
: "${PREBUILT_DIR:=}"
STATE=$ROOT/.runtime
BASE=ccce693d0b2cdea2ee3de98cc8a8111e05cbcdf7
TP=4
ROPE_ROWS=$((CONTEXT + 4096))
if [[ -n $PREBUILT_DIR && -x $PREBUILT_DIR/bin/tensorfold-dsv41 && -s $PREBUILT_DIR/share/tp_mailbox.fatbin ]]; then
  BIN=$PREBUILT_DIR/bin
  export TF_TP_KERNEL_IMAGE=$PREBUILT_DIR/share/tp_mailbox.fatbin
  if [[ -d $PREBUILT_DIR/lib ]]; then
    export LD_LIBRARY_PATH="$PREBUILT_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
else
  BIN=$STATE/install/bin
  export TF_TP_KERNEL_IMAGE=$STATE/install/tp_mailbox.fatbin
  if [[ -d $STATE/install/lib ]]; then
    export LD_LIBRARY_PATH="$STATE/install/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
fi
mkdir -p "$STATE" "$STATE/calib"
die() { printf '%s\n' "$*" >&2; exit 1; }

validate_config() {
  [[ $MODEL_DIR == /* && -d $MODEL_DIR ]] || die 'Set MODEL_DIR to an absolute checkpoint directory.'
  [[ $PORT =~ ^[1-9][0-9]{0,4}$ ]] && ((PORT <= 65535)) || die 'Invalid PORT.'
  [[ $HOST == 127.0.0.1 || $HOST == localhost || -n $API_KEY ]] || die 'Set API_KEY before binding a public interface.'
  [[ $API_KEY != *[[:space:]]* ]] || die 'API_KEY must not contain whitespace.'
  [[ $FITQ_PROFILE == default || $FITQ_PROFILE == long-sessions ]] || die 'FITQ_PROFILE must be default or long-sessions.'
  [[ $TF_DSV41_MHC_A2 =~ ^[01]$ ]] || die 'TF_DSV41_MHC_A2 must be 0 or 1.'
  if [[ $TF_DSV41_MHC_A2 == 1 ]]; then
    [[ $TF_DSV41_MHC_UNTILED == 0 ]] || die 'Select one mHC exchange. Set TF_DSV41_MHC_UNTILED=0 with A2.'
    [[ -s patches/recipe-only/0007-a2-decode-mhc.patch ]] || die 'Build this fork before enabling A2 decode.'
  fi
  [[ $TF_DSV41_MHC_UNTILED =~ ^[01]$ ]] || die 'TF_DSV41_MHC_UNTILED must be 0 or 1.'
  if [[ $TF_DSV41_MHC_UNTILED == 1 && ! -s patches/recipe-only/0006-untiled-decode-mhc.patch ]]; then
    die 'Build the serving image from this checkout before enabling untiled decode.'
  fi
  [[ $DRAFT_DEPTH =~ ^[567]$ ]] || die 'DRAFT_DEPTH must be 5, 6 or 7.'
  [[ $ROWS_CAP =~ ^[1-9][0-9]*$ ]] && ((ROWS_CAP >= 16 && ROWS_CAP <= 64)) || die 'ROWS_CAP must be 16..64.'
  [[ $CONTEXT =~ ^[1-9][0-9]*$ ]] && ((CONTEXT >= 4096 && CONTEXT <= 1048576)) || die 'CONTEXT must be 4096..1048576.'
  [[ $MAX_TOKENS =~ ^[1-9][0-9]*$ ]] && ((MAX_TOKENS <= CONTEXT)) || die 'Invalid MAX_TOKENS.'
  [[ $SESSION_RAM_MIB =~ ^[1-9][0-9]*$ ]] || die 'Invalid SESSION_RAM_MIB.'
  for option in CONCURRENT_DRAFT WKV_COMPACT EDIT_LEARNER GUMBEL_DIRECT DRAFT_1AG; do
    [[ ${!option} =~ ^[01]$ ]] || die "$option must be 0 or 1."
  done
}

# Pin the profile on every rank. Only full replay chunks use replicated attention.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3
export TF_EXPERIMENTAL=deepseek TF_LOAD_DIRECT=1 TF_LOAD_PREFETCH=4
export TF_TP_WORLD=$TP TF_TP_MASTER=127.0.0.1 TF_TP_LISTEN=127.0.0.1 TF_TP_PORT=29500
export TF_TP_INBOX=device TF_COMM_BACKEND=mailbox TF_TP_MAILBOX_MAX_KB=40960 TF_TP_MAILBOX_BF16Z=1
export TF_DSV41_ASSETS=$STATE/assets TF_DSV41_CALIB_DIR=$STATE/calib
# The engine's calibration cache key omits the exchange implementation.
if [[ $TF_DSV41_MHC_A2 == 1 ]]; then
  export TF_DSV41_MHC_A2
  export TF_DSV41_CALIB_DIR=$STATE/calib/a2-mhc
  mkdir -p "$TF_DSV41_CALIB_DIR"
elif [[ $TF_DSV41_MHC_UNTILED == 1 ]]; then
  export TF_DSV41_MHC_UNTILED
  export TF_DSV41_CALIB_DIR=$STATE/calib/untiled-mhc
  mkdir -p "$TF_DSV41_CALIB_DIR"
fi
export TF_DSV41_SLOTS=16 TF_DSV41_POOL_TOKENS=3145728 TF_DSV41_ROWS_CAP=$ROWS_CAP TF_DSV41_KV_SPLIT=0
export TF_DSV41_PREFILL=replay TF_DSV41_OWN_PREFILL=1 TF_DSV41_PROMPT_TAIL=verify
export TF_DSV41_PF_4K=1 TF_DSV41_PF_4K_MEMORY_OK=1 TF_DSV41_PF_TBO=1 TF_DSV41_BRANCHES=1
export TF_DSV41_REPL_ATTN=1 TF_DSV41_MHC_DEFER=1 TF_DSV41_INDEX_TP_SHARD=1 TF_DSV41_INDEX_PAGES=1
export TF_DSV41_INDEX_BUDGET_MIB=32 TF_DSV41_BATCH_INVARIANT=0 TF_DSV41_R1=0
export TF_DSV41_ENGRAM_SHM=1 TF_DSV41_ENGRAM_GATE=0 TF_DSV41_ENGRAM_WARM=1
export TF_DSV41_ENGRAM_COMPACT_WKV=$WKV_COMPACT TF_DSV41_SESSION_RAM_MIB=$SESSION_RAM_MIB
export TF_DSV41_DSPARK_BLOCK=$DRAFT_DEPTH TF_DSV41_PLD=$EDIT_LEARNER TF_X3_COPY_CAP=5
export TF_DSV41_DSPARK_CONC_K=$CONCURRENT_DRAFT TF_DSV41_DRAFT_PLAIN_STREAMS=2
unset TF_DSV41_DSPARK_CONC_B2 TF_DSV41_DSPARK_CONC_B4 TF_DSV41_DSPARK_CONC_B8 TF_DSV41_SLOT_DRAFT_GROUP
export TF_DSV41_SLOT_DRAFTS=1 TF_DSV41_DRAFT_GRAPHS=1
export TF_DSV41_DRAFT_1AG=$DRAFT_1AG
if [[ $DRAFT_1AG == 1 ]]; then
  export TF_DSV41_DRAFT_CHAIN=0
else
  export TF_DSV41_DRAFT_CHAIN=1
fi
export TF_DSV41_GRAPHS=1 TF_DSV41_GRAPHS_MAX=128 TF_DSV41_GRAPH_MARKS=8 TF_DSV41_GREEDY_GPU=1
export TF_DSV41_SAMPLING=1 TF_DSV41_GUMBEL_DIRECT=$GUMBEL_DIRECT
export TF_DSV41_DEPTH=cost TF_DSV41_DRAFT_SKIP=1 TF_DSV41_CALIB=zig TF_DSV41_CALIB_CYCLE=6
export TF_DSV41_CALIB_RECHECK=6 TF_DSV41_CALIB_REPS=7 TF_DSV41_CALIB_WARM=2 TF_EDIT_COPY_DRAFT=0

# Interleave prefill with decode and keep more independent histories between turns.
# At 2K rows we can reuse the wide prefill workspace and attention replica budget for KV.
if [[ $FITQ_PROFILE == long-sessions ]]; then
  export TF_DSV41_PF_4K=0 TF_DSV41_PF_4K_MEMORY_OK=0 TF_DSV41_PF_TBO=0 TF_DSV41_REPL_ATTN=0
  export TF_DSV41_PREFILL_PIECES=1 TF_DSV41_PREFILL_ROWS=2048 TF_DSV41_PREFILL_SHARE=0.5
  export TF_DSV41_POOL_TOKENS=7340032
fi

export MODEL_DIR API_KEY
export SERVED_NAME=deepseek-v4.1-flash
client_host=$HOST
if [[ $HOST == 0.0.0.0 ]]; then client_host=127.0.0.1; fi
export BASE_URL=http://$client_host:$PORT/v1
if [[ -n $API_KEY ]]; then export TENSORFOLD_API_KEY=$API_KEY; else unset TENSORFOLD_API_KEY; fi

patch_hash() {
  sha256sum patches/SHA256SUMS | awk '{print $1}'
}

check_patches() {
  sha256sum --check --strict patches/SHA256SUMS
  diff -u <(awk '{print $2}' patches/SHA256SUMS) <(printf '%s\n' patches/upstream/*.patch patches/recipe-only/*.patch)
}

model_signature() {
  {
    printf '%s\n' "$MODEL_DIR"
    sha256sum "$MODEL_DIR"/{fitq_manifest.json,config.json,tokenizer.json}
    stat -Lc '%n %s %y %i' "$MODEL_DIR"/*.safetensors
  } | sha256sum | cut -d' ' -f1
}

signature() {
  {
    printf '%s\n' "$BASE" "$MODEL_DIR" "$ROPE_ROWS" "${PREBUILT_DIR:-native}"
    sha256sum patches/SHA256SUMS scripts/prepare.sh
    model_signature
  } | sha256sum | cut -d' ' -f1
}
