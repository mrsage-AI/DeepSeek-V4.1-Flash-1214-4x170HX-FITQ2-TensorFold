#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/config.sh"
printf '%s\n' \
  "DeepSeek-V4.1-Flash-1214 · FITQ 2.60 bpw · 4 × CMP 170HX" \
  "Endpoint  $BASE_URL    Model  $SERVED_NAME" \
  "Context   $CONTEXT tokens    Shared KV  $TF_DSV41_POOL_TOKENS tokens" \
  "DSpark    K=$DRAFT_DEPTH    Edits  $EDIT_LEARNER    Compact WKV  $WKV_COMPACT    Concurrent  $CONCURRENT_DRAFT" \
  "Decode exchange requested  A2=$TF_DSV41_MHC_A2  Untiled=$TF_DSV41_MHC_UNTILED" \
  "Logs      $STATE/logs"
if [[ $CONCURRENT_DRAFT == 1 && $ROWS_CAP -gt 16 ]]; then echo 'Concurrent proposals above 16 rows can change the generated text.'; fi
