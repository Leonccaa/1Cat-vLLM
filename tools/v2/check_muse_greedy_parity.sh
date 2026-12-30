#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2025-2026 1CatAI and contributors
# Muse-Glimmer DFlash2 greedy parity.
# logprobs (reference) must not change IDs vs no-logprobs (verify).
set -euo pipefail
umask 077
mode=${1:?usage: check_muse_greedy_parity.sh reference|verify DIR LOOPBACK_PORT}
dir=${2:?usage: check_muse_greedy_parity.sh reference|verify DIR LOOPBACK_PORT}
port=${3:?usage: check_muse_greedy_parity.sh reference|verify DIR LOOPBACK_PORT}
if [[ $mode != reference && $mode != verify ]] ||
   [[ ! $port =~ ^[0-9]{1,5}$ ]] || ((10#$port < 1 || 10#$port > 65535)); then
  echo "invalid mode/port" >&2
  exit 2
fi
base="http://127.0.0.1:$port"
mkdir -p "$dir"
model=$(curl -fsS --noproxy '*' --max-time 30 "$base/v1/1cat/status" |
  jq -er '.model.served_model_name // empty') ||
  { echo "cannot resolve served model from $base/v1/1cat/status" >&2
    exit 2; }

fail=0
for i in {1..10}; do
  file="$dir/$mode.$i"
  prompt="Describe $i properties of the integer $((i * 17 + 1)). Explain each carefully."
  jq -n --arg prompt "$prompt" --arg model "$model" \
    --argjson logprobs "$([[ $mode == reference ]] && echo true || echo false)" '
    {
      model: $model,
      messages: [{role: "user", content: $prompt}],
      temperature: 0,
      seed: 42,
      stream: false,
      return_token_ids: true,
      thinking_budget: 96,
      max_tokens: 160,
      chat_template_kwargs: {enable_thinking: true, reasoning_effort: "high"}
    } + (if $logprobs then {logprobs: true, top_logprobs: 5} else {} end)' |
    curl -fsS --noproxy '*' --max-time 120 --json @- "$base/v1/chat/completions" >"$file" ||
    { echo "request $i failed" >&2; fail=1; continue; }

  jq -es -e --arg mode "$mode" '
    length == 1 and
    (.[0].metrics.speculative_decoding.num_draft_tokens | type == "number" and . > 0) and
    (.[0].usage.prompt_cache_hit_tokens | type == "number") and
    (.[0].choices[0].token_ids | length == 160 and all(type == "number")) and
    (if $mode == "reference" then
       (.[0].choices[0].logprobs.content | length == 160)
     else
       (.[0].choices[0].logprobs.content == null)
     end)' "$file" >/dev/null ||
    { echo "invalid/missing fields request $i" >&2; fail=1; continue; }

  if [[ $mode == verify ]]; then
    if [[ ! -f "$dir/reference.$i" ]] ||
       ! jq -es -e '
         length == 2 and
         .[0].usage.prompt_cache_hit_tokens == .[1].usage.prompt_cache_hit_tokens and
         .[0].choices[0].token_ids == .[1].choices[0].token_ids' \
         "$dir/reference.$i" "$file" >/dev/null; then
      echo "mismatch request $i" >&2
      fail=1
    fi
  fi
done

if ((fail == 0)); then
  echo "$mode passed 10/10"
else
  echo "$mode FAILED" >&2
fi
exit "$fail"
