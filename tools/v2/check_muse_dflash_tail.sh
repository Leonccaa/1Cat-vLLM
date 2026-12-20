#!/usr/bin/env bash
# 1CatRT distribution: LicenseRef-MITNC-1.0 (LICENSE). Header updated by 1CatAI. See NOTICE.
# SPDX-License-Identifier: Apache-2.0
# Live regression for Muse-Glimmer 1.5 30B NVFP4, TP4, FP16 KV, dynamic DFlash-2 K<=7.
# Run against an idle local server with at least four slots. The shorter
# decodes take an ordinary last step while the first request is still drafting.
set -euo pipefail
base=${1:?pass the server base URL without /v1}
base=${base%/}
request() { curl -fsS --max-time 90 "$@"; }
status() { request "$base/v1/1cat/status"; }
model=$(status | jq -er '
    select(.model.family == "muse_glimmer" and .model.speculative.method == "dflash2"
        and .model.speculative.dynamic and .model.speculative.num_speculative_tokens == 7
        and .kv.configured_max_concurrency >= 4) | .model.served_model_name')

prompts=(
    '用一句话解释什么是前缀缓存。'
    'Write a Python function that returns the square of x.'
    '给出一条SQL，查找所有年龄超过18的用户。'
    'Translate into English: 昨天下午我在公园里见到了我的老朋友。'
)
rows=$(
    for prompt in "${prompts[@]}"; do
        jq -nc --arg q "$prompt" --arg model "$model" \
            '{model:$model, messages:[{role:"user",content:$q}], reasoning_effort:"xhigh"}' |
            request --json @- "$base/tokenize" | jq -ce '.tokens | select(length > 0)'
    done | jq -cse 'select(length == 4)'
)
first_row() {
    jq -nc --arg model "$model" --argjson rows "$1" \
        '{model:$model, prompt:$rows, temperature:0, seed:42, max_tokens:96,
          return_token_ids:true, logprobs:5}' |
        request --json @- "$base/v1/completions" |
        jq -ce --argjson count "$2" '.choices | select(length == $count)
            | .[] | select(.index == 0) | .token_ids | select(length == 96)'
}

solo=$(first_row "$(jq -c '.[0:1]' <<<"$rows")" 1)
before=$(status | jq -e '.model.speculative.regular_decode_steps')
for wave in 1 2 3; do
    batch=$(first_row "$rows" 4)
    jq -ne --argjson a "$solo" --argjson b "$batch" --argjson w "$wave" '
        if $a == $b then true else
            first(range(0;96) | select($a[.] != $b[.])) as $i |
            error("wave \($w) at \($i): solo=\($a[$i]) batch=\($b[$i])")
        end' >/dev/null
done
status | jq -e --argjson before "$before" '
    if .model.speculative.regular_decode_steps > $before then true
    else error("ordinary decode tail not exercised") end' >/dev/null
echo "PASS: first request matched all 96 tokens in three four-way batches"
