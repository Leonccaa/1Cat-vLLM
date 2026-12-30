#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2025-2026 1CatAI and contributors
# 1CatRT 2.0.0 — 20-Gate Zero-Torch / Zero-Python / Zero-Getenv / Anti-Rot Hygiene Gate.
set -euo pipefail
export LC_ALL=C

MODE=""
STRICT_FMT=0
ARGS=()
for arg in "$@"; do
  case "$arg" in
    --strict-fmt)
      STRICT_FMT=1
      ;;
    --check-source|--check-elf|--all)
      if [ -z "$MODE" ]; then
        MODE="$arg"
      else
        ARGS+=("$arg")
      fi
      ;;
    *)
      ARGS+=("$arg")
      ;;
  esac
done

TARGET="${ARGS[0]:-.}"
BUILD_TARGET="${ARGS[1]:-build}"
FAILS=0

err() { echo "[v2-hygiene] FAIL: $*" >&2; FAILS=$((FAILS + 1)); }
ok()  { echo "[v2-hygiene] PASS: $*"; }

extract_c_abi_symbols() {
  local hdr_dir="$1"
  awk '
  FNR == 1 { in_blk = 0 }
  {
    line = $0
    if (in_blk) {
      if (match(line, /\*\//)) {
        line = substr(line, RSTART + RLENGTH)
        in_blk = 0
      } else {
        next
      }
    }
    while (match(line, /\/\*/)) {
      pre = substr(line, 1, RSTART - 1)
      rest = substr(line, RSTART + 2)
      if (match(rest, /\*\//)) {
        line = pre " " substr(rest, RSTART + RLENGTH)
      } else {
        line = pre
        in_blk = 1
        break
      }
    }
    sub(/\/\/.*$/, "", line)
    if (line ~ /^[[:space:]]*#/) next
    if (line ~ /^[[:space:]]*(typedef|struct|enum|union|\})/) next
    while (match(line, /(^|[^A-Za-z0-9_])onecat_[A-Za-z0-9_]+[[:space:]]*\(/)) {
      tok = substr(line, RSTART, RLENGTH)
      sub(/^[^A-Za-z0-9_]*/, "", tok)
      sub(/[[:space:]]*\($/, "", tok)
      print tok
      line = substr(line, RSTART + RLENGTH)
    }
  }
  ' "$hdr_dir"/*.h | sort -u
}

extract_rust_ffi_symbols() {
  local ffi_rs="$1"
  awk '
  /extern[[:space:]]+"C"[[:space:]]*\{/ { in_ext = 1; next }
  /onecat_ffi_dispatch![[:space:]]*\{/ { in_ext = 1; next }
  in_ext && /^\}/ { in_ext = 0; next }
  in_ext {
    line = $0
    sub(/\/\/.*$/, "", line)
    if (match(line, /(^|[^A-Za-z0-9_])fn[[:space:]]+onecat_[A-Za-z0-9_]+[[:space:]]*\(/)) {
      tok = substr(line, RSTART, RLENGTH)
      sub(/^.*fn[[:space:]]+/, "", tok)
      sub(/[[:space:]]*\($/, "", tok)
      print tok
    }
  }
  ' "$ffi_rs" | sort -u
}

check_source() {
  local root="$1"
  local core="$root/csrc/core"
  local sm70="$root/csrc/sm70"
  local sm75="$root/csrc/sm75"
  local sm80="$root/csrc/sm80"
  local sm86="$root/csrc/sm86"
  local hdr_dir="$core/include/onecat"
  [ -d "$hdr_dir" ] || hdr_dir="$sm70/include/onecat"

  local csrc_trees=()
  local kernel_trees=()
  for t in "$core" "$sm70" "$sm75" "$sm80" "$sm86"; do
    if [ -d "$t" ]; then
      csrc_trees+=("$t")
      if [ -d "$t/kernels" ]; then
        kernel_trees+=("$t/kernels")
      fi
    fi
  done

  # 1. Public C ABI headers must NEVER include CUDA, Torch, Python, or NCCL headers.
  if [ -d "$hdr_dir" ]; then
    if grep -rnE '#include\s*[<"](cuda|cublas|nccl|torch|ATen|c10|Python|pybind)' "$hdr_dir" >/dev/null 2>&1; then
      err "Public C ABI headers under $hdr_dir leaked CUDA/Torch/Python headers:"
      grep -rnE '#include\s*[<"](cuda|cublas|nccl|torch|ATen|c10|Python|pybind)' "$hdr_dir" >&2
    else
      ok "Public C ABI headers (include/onecat/) are 100% pure C"
    fi
  fi

  # 2. All csrc/{core,sm70,sm75,sm80,sm86}/ trees must contain ZERO Torch / ATen / c10 / Python includes.
  if [ "${#csrc_trees[@]}" -gt 0 ]; then
    if grep -rnE '#include\s*[<"](torch|ATen|c10|Python|pybind)' "${csrc_trees[@]}" >/dev/null 2>&1; then
      err "csrc/ contains forbidden Torch/Python includes:"
      grep -rnE '#include\s*[<"](torch|ATen|c10|Python|pybind)' "${csrc_trees[@]}" >&2
    else
      ok "csrc/{core,sm70,sm75,sm80,sm86}/ has ZERO Torch / ATen / c10 / Python includes"
    fi
  fi

  # 3. Hot kernels under csrc/*/kernels/ must NEVER call getenv() (ignoring // comments).
  if [ "${#kernel_trees[@]}" -gt 0 ]; then
    local getenv_hits
    getenv_hits="$(grep -rnE '\bgetenv\s*\(' "${kernel_trees[@]}" | grep -vE '^[^:]+:[0-9]+:[[:space:]]*//' || true)"
    if [ -n "$getenv_hits" ]; then
      err "csrc/*/kernels/ contains forbidden hot-path getenv() calls:"
      echo "$getenv_hits" >&2
    else
      ok "csrc/*/kernels/ has ZERO hot-path getenv() calls"
    fi

    # 4. Enforce capability-family directory taxonomy only (zero model-named kernel dirs!).
    local allowed="common gemm attention moe norm_quant ssm spec_decode vision"
    for kt in "${kernel_trees[@]}"; do
      for d in "$kt"/*/; do
        [ -d "$d" ] || continue
        local base
        base="$(basename "$d")"
        if ! echo " $allowed " | grep -q " $base "; then
          err "Forbidden kernel directory '$base' under $kt (allowed: $allowed)"
        fi
      done
    done
    ok "csrc/*/kernels/ follows strict capability-family taxonomy"
  fi

  # 5. Enforce EngineConfig hard cap (<= 25 typed fields; zero env-var zoo).
  local cfg_rs="$root/crates/onecat-plan/src/config.rs"
  if [ -f "$cfg_rs" ]; then
    local field_count
    field_count="$(awk '/^pub struct EngineConfig \{/{in_s=1; next} /^\}/{if(in_s){exit}} in_s && /^[[:space:]]*pub [a-zA-Z0-9_]+:/{c++} END{print c+0}' "$cfg_rs")"
    if [ "$field_count" -gt 25 ]; then
      err "EngineConfig has $field_count fields (hard cap is <= 25)"
    else
      ok "EngineConfig typed field count = $field_count (<= 25 cap)"
    fi
  fi

  # 6. Ban production CUDA build.py trees from leaking back into benchmarks/.
  for leaked in \
    "$root/benchmarks/deepseek_v41/v41k/build.py" \
    "$root/benchmarks/deepseek_v41/v41idx/build.py" \
    "$root/benchmarks/deepseek_v41/v41prefmoe/build.py"; do
    if [ -f "$leaked" ]; then
      err "Forbidden scattered production build.py found: $leaked"
    fi
  done
  ok "Zero scattered benchmarks/deepseek_v41/*/build.py trees"

  # 7. Enforce single-source FFI: `extern "C"` ONLY permitted in crates/onecat-sys/.
  if [ -d "$root/crates" ]; then
    local extc_hits
    extc_hits="$(grep -rnE 'extern[[:space:]]+"C"' "$root/crates" --exclude-dir=onecat-sys --include='*.rs' | grep -vE '^[^:]+:[0-9]+:[[:space:]]*//' || true)"
    if [ -n "$extc_hits" ]; then
      err "Forbidden extern \"C\" outside crates/onecat-sys/:"
      echo "$extc_hits" >&2
    else
      ok "Single-source FFI clean: extern \"C\" strictly confined to crates/onecat-sys/"
    fi
  fi

  # 8. Enforce ZERO `unsafe` in model, engine, serving, and vision layers.
  local unsafe_hits=""
  for safe_crate in "$root/crates/onecat-models/src" "$root/crates/onecat-engine/src" "$root/crates/onecat-serve/src" "$root/crates/onecat-vision/src"; do
    if [ -d "$safe_crate" ]; then
      local h
      h="$(grep -rnE '\bunsafe\b' "$safe_crate" --include='*.rs' | grep -vE '^[^:]+:[0-9]+:[[:space:]]*//' || true)"
      if [ -n "$h" ]; then
        unsafe_hits="${unsafe_hits}${h}"$'\n'
      fi
    fi
  done
  if [ -n "$unsafe_hits" ]; then
    err "Forbidden unsafe blocks in crates/onecat-{models,engine,serve,vision}:"
    echo "$unsafe_hits" >&2
  else
    ok "Zero unsafe blocks in crates/onecat-models/, onecat-engine/, onecat-serve/, and onecat-vision/"
  fi

  # 9. Cohesive-first anti-monolith Rust LOC caps:
  #    - Default cap: <= 800 LOC for all non-onecat-sys .rs files.
  #    - Explicitly allowlisted cohesive core modules (tools/v2/loc_allowlist.txt):
  #      <= listed cap (801..=1600) and must carry `// onecat-loc-exempt:` in first 10 lines when > 800 LOC.
  local loc_allowlist="$root/tools/v2/loc_allowlist.txt"
  local allow_file_arg=""
  local loc_issues=""
  local allowlist_count=0
  if [ -f "$loc_allowlist" ]; then
    allow_file_arg="$loc_allowlist"
    local allow_errs
    allow_errs="$(awk '
      /^[[:space:]]*$/ || /^[[:space:]]*#/ { next }
      {
        raw = $0
        hash_pos = index(raw, "#")
        if (hash_pos == 0) {
          printf "loc_allowlist.txt:%d: missing # <reason> comment\n", NR
          next
        }
        reason = substr(raw, hash_pos + 1)
        gsub(/^[[:space:]]+|[[:space:]]+$/, "", reason)
        if (reason == "") {
          printf "loc_allowlist.txt:%d: empty # <reason> comment\n", NR
          next
        }
        head = substr(raw, 1, hash_pos - 1)
        gsub(/^[[:space:]]+|[[:space:]]+$/, "", head)
        n = split(head, f, /[[:space:]]+/)
        if (n != 2) {
          printf "loc_allowlist.txt:%d: expected `<rel_path> <max_loc> # <reason>`\n", NR
          next
        }
        rel = f[1]
        cap = f[2]
        if (rel in seen) {
          printf "loc_allowlist.txt:%d: duplicate entry for %s\n", NR, rel
          next
        }
        seen[rel] = 1
        if (cap !~ /^[0-9]+$/ || cap + 0 <= 800 || cap + 0 > 1600) {
          printf "loc_allowlist.txt:%d: invalid cap %s for %s (must be 801..=1600)\n", NR, cap, rel
          next
        }
      }
    ' "$loc_allowlist")"
    if [ -n "$allow_errs" ]; then
      loc_issues="${loc_issues}${allow_errs}"$'\n'
    fi
    while IFS= read -r entry_path; do
      [ -n "$entry_path" ] || continue
      allowlist_count=$((allowlist_count + 1))
      if [ ! -f "$root/$entry_path" ]; then
        loc_issues="${loc_issues}loc_allowlist.txt: stale entry (file not found): ${entry_path}"$'\n'
      fi
    done < <(awk '!/^[[:space:]]*$/ && !/^[[:space:]]*#/ { print $1 }' "$loc_allowlist")
  fi

  local rs_loc_table
  rs_loc_table="$(find "$root/crates" \
    \( -path "$root/crates/target" -o -path "$root/crates/onecat-sys" \) -prune -o \
    -type f -name '*.rs' -exec wc -l {} + 2>/dev/null \
    | awk '$2 != "total" && NF >= 2 { print $1 " " $2 }' || true)"

  if [ -n "$rs_loc_table" ]; then
    local rs_over_800
    rs_over_800="$(printf '%s\n' "$rs_loc_table" | awk -v root="$root" -v allow_file="$allow_file_arg" '
      BEGIN {
        prefix = root
        sub(/\/+$/, "", prefix)
        prefix = prefix "/"
        if (allow_file != "") {
          while ((getline line < allow_file) > 0) {
            if (line ~ /^[[:space:]]*$/ || line ~ /^[[:space:]]*#/) continue
            sub(/#.*$/, "", line)
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", line)
            n = split(line, f, /[[:space:]]+/)
            if (n >= 2 && f[2] ~ /^[0-9]+$/) {
              allow[f[1]] = f[2] + 0
            }
          }
          close(allow_file)
        }
      }
      {
        loc = $1 + 0
        path = $2
        rel = path
        if (substr(rel, 1, length(prefix)) == prefix) {
          rel = substr(rel, length(prefix) + 1)
        } else if (substr(rel, 1, 2) == "./") {
          rel = substr(rel, 3)
        }
        if (loc <= 800) next
        if (!(rel in allow)) {
          printf "FAIL:%s:%d (exceeds 800 LOC default cap; not in tools/v2/loc_allowlist.txt)\n", rel, loc
        } else if (loc > allow[rel]) {
          printf "FAIL:%s:%d (exceeds allowlisted cap %d)\n", rel, loc, allow[rel]
        } else {
          printf "CHECK_HEADER:%s:%s:%d\n", path, rel, loc
        }
      }
    ')"
    if [ -n "$rs_over_800" ]; then
      local rec rest fpath frel floc
      while IFS= read -r rec; do
        [ -n "$rec" ] || continue
        case "$rec" in
          FAIL:*)
            loc_issues="${loc_issues}${rec#FAIL:}"$'\n'
            ;;
          CHECK_HEADER:*)
            rest="${rec#CHECK_HEADER:}"
            fpath="${rest%%:*}"
            rest="${rest#*:}"
            frel="${rest%%:*}"
            floc="${rest#*:}"
            if ! head -n 10 "$fpath" | grep -q '// onecat-loc-exempt:'; then
              loc_issues="${loc_issues}${frel}:${floc} (allowlisted >800 LOC file missing '// onecat-loc-exempt:' marker in first 10 lines)"$'\n'
            fi
            ;;
        esac
      done <<< "$rs_over_800"
    fi
  fi

  if [ -n "$loc_issues" ]; then
    err "Rust LOC governance violation(s) (800 default / 1600 allowlisted ceiling):"
    printf '%s' "$loc_issues" >&2
  else
    ok "Cohesive-first Rust LOC gate clean (800 default / 1600 allowlisted ceiling; ${allowlist_count} allowlisted)"
  fi

  # 10. Anti-monolith CUDA kernel/comm file LOC cap (<= 1500 LOC).
  local cuda_cap_dirs=("${kernel_trees[@]}")
  for ct in "$core/comm" "$sm70/comm" "$sm75/comm" "$sm80/comm" "$sm86/comm"; do
    [ -d "$ct" ] && cuda_cap_dirs+=("$ct")
  done
  local big_cu=""
  if [ "${#cuda_cap_dirs[@]}" -gt 0 ]; then
    big_cu="$(find "${cuda_cap_dirs[@]}" -type f \( -name '*.cu' -o -name '*.cuh' \) -exec wc -l {} + 2>/dev/null | awk '$2 != "total" && $1 > 1500 {print $2 ":" $1}' || true)"
  fi
  if [ -n "$big_cu" ]; then
    err "CUDA monolith files exceeding 1500 LOC cap:"
    echo "$big_cu" >&2
  else
    ok "Anti-monolith CUDA cap clean (all kernels/comm .cu/.cuh <= 1500 LOC)"
  fi

  # 11. Anti-monolith public C ABI header LOC cap (<= 800 LOC).
  local big_hdr
  big_hdr="$(find "$hdr_dir" -name '*.h' -exec wc -l {} + 2>/dev/null | awk '$2 != "total" && $1 > 800 {print $2 ":" $1}' || true)"
  if [ -n "$big_hdr" ]; then
    err "Public C ABI header exceeding 800 LOC cap:"
    echo "$big_hdr" >&2
  else
    ok "Anti-monolith C ABI header cap clean (all include/onecat/*.h <= 800 LOC)"
  fi

  # 12. Enforce ZERO Python (.py) files under csrc/, crates/, tools/v2/, docker/, .github/.
  local py_dirs=()
  for d in "$root/csrc" "$root/crates" "$root/tools/v2" "$root/docker" "$root/.github"; do
    if [ -d "$d" ]; then
      py_dirs+=("$d")
    fi
  done
  if [ "${#py_dirs[@]}" -gt 0 ]; then
    local py_hits
    py_hits="$(find "${py_dirs[@]}" -type f -name '*.py' 2>/dev/null | sort || true)"
    if [ -n "$py_hits" ]; then
      err "Forbidden Python (.py) files found under csrc/, crates/, tools/v2/, docker/, .github/:"
      echo "$py_hits" >&2
    else
      ok "Zero Python (.py) files under csrc/, crates/, tools/v2/, docker/, .github/"
    fi
  fi

  # 13. Rust Format, Clippy & Zero `clippy::too_many_arguments` in `onecat-ops`.
  if [ -d "$root/crates/onecat-ops/src" ]; then
    local tma_hits
    tma_hits="$(grep -rnE '#!?\[allow\([^]]*clippy::too_many_arguments[^]]*\)\]' "$root/crates/onecat-ops/src" --include='*.rs' | grep -vE '^[^:]+:[0-9]+:[[:space:]]*//' || true)"
    if [ -n "$tma_hits" ]; then
      err "Forbidden clippy::too_many_arguments allow attribute under crates/onecat-ops/src/:"
      echo "$tma_hits" >&2
    else
      ok "Zero clippy::too_many_arguments exemptions under crates/onecat-ops/src/"
    fi
  fi
  if [ "$STRICT_FMT" -eq 1 ]; then
    if command -v cargo >/dev/null 2>&1 && cargo fmt --version >/dev/null 2>&1; then
      if cargo fmt --manifest-path "$root/crates/Cargo.toml" --all -- --check; then
        ok "cargo fmt --all -- --check clean"
      else
        err "cargo fmt --all -- --check failed"
      fi
      if cargo clippy --version >/dev/null 2>&1; then
        if cargo clippy --manifest-path "$root/crates/Cargo.toml" --workspace --locked --all-targets -- -D warnings; then
          ok "cargo clippy --workspace --all-targets -- -D warnings clean"
        else
          err "cargo clippy --workspace --all-targets -- -D warnings failed"
        fi
      else
        err "--strict-fmt requires clippy"
      fi
    else
      err "--strict-fmt requires cargo and rustfmt"
    fi
  fi

  # 14. Zero Model/Shape-Prefixed C ABI & 1:1 Header<->FFI Symbol Parity.
  local ffi_rs="$root/crates/onecat-sys/src/ffi.rs"
  if [ -d "$hdr_dir" ]; then
    local c_syms
    c_syms="$(extract_c_abi_symbols "$hdr_dir")"
    local bad_abi
    bad_abi="$(printf '%s\n' "$c_syms" | grep -E 'onecat_(qwen|qwen4|v41|deepseek|dflash2|dspark|llama|inkling)_|_(h2048|e256|m8_g4|5l|tp4)($|_)' || true)"
    if [ -n "$bad_abi" ]; then
      err "Forbidden model/shape-prefixed C ABI declarations under include/onecat/:"
      echo "$bad_abi" >&2
    else
      ok "Zero model/shape-prefixed C ABI declarations under include/onecat/"
    fi

    if [ -f "$ffi_rs" ]; then
      local ffi_syms dead_c phantom_ffi
      ffi_syms="$(extract_rust_ffi_symbols "$ffi_rs")"
      dead_c="$(comm -23 <(printf '%s\n' "$c_syms") <(printf '%s\n' "$ffi_syms"))"
      phantom_ffi="$(comm -13 <(printf '%s\n' "$c_syms") <(printf '%s\n' "$ffi_syms"))"
      if [ -n "$dead_c" ] || [ -n "$phantom_ffi" ]; then
        err "C ABI Header <-> Rust FFI symbol parity mismatch:"
        if [ -n "$dead_c" ]; then
          echo "  Declared in C headers but missing in crates/onecat-sys/src/ffi.rs:" >&2
          printf '%s\n' "$dead_c" | sed 's/^/    /' >&2
        fi
        if [ -n "$phantom_ffi" ]; then
          echo "  Declared in crates/onecat-sys/src/ffi.rs but missing in C headers:" >&2
          printf '%s\n' "$phantom_ffi" | sed 's/^/    /' >&2
        fi
      else
        local sym_count
        sym_count="$(printf '%s\n' "$c_syms" | grep -c '^onecat_' || true)"
        ok "1:1 C ABI Header <-> Rust FFI symbol parity clean ($sym_count symbols)"
      fi
    fi
  fi

  # 15. Zero Production unwrap()/expect() & Zero V1 Zombie Bloat.
  local prod_rs_files=()
  for crate_name in onecat-kv onecat-weights onecat-vision onecat-plan onecat-models onecat-engine onecat-serve onecat-cli; do
    local crate_src="$root/crates/$crate_name/src"
    if [ -d "$crate_src" ]; then
      while IFS= read -r f; do
        prod_rs_files+=("$f")
      done < <(find "$crate_src" -type f -name '*.rs' ! -name '*_tests.rs' ! -name 'tests.rs' ! -path '*/tests/*' | sort)
    fi
  done
  if [ "${#prod_rs_files[@]}" -gt 0 ]; then
    local unwrap_hits
    unwrap_hits="$(awk '
      FNR == 1 {
        in_test_tail = 0
        pending_cfg = 0
        in_cfg_block = 0
        cfg_depth = 0
      }
      in_test_tail { next }
      {
        line = $0
        if (line ~ /^[[:space:]]*\/\//) next
        if (in_cfg_block) {
          tmp = line
          cfg_depth += gsub(/\{/, "{", tmp) - gsub(/\}/, "}", tmp)
          if (cfg_depth <= 0) {
            in_cfg_block = 0
            cfg_depth = 0
          }
          next
        }
        if (line ~ /^[[:space:]]*#\[cfg\(test\)\]/) {
          pending_cfg = 1
          next
        }
        if (pending_cfg) {
          if (line ~ /^[[:space:]]*$/ || line ~ /^[[:space:]]*#\[/) {
            next
          }
          if (line ~ /^[[:space:]]*(pub([[:space:]]*\([^)]*\))?[[:space:]]+)?mod[[:space:]]+[A-Za-z0-9_]+[[:space:]]*\{/) {
            in_test_tail = 1
            pending_cfg = 0
            next
          }
          if (line ~ /;[[:space:]]*$/) {
            pending_cfg = 0
            next
          }
          tmp = line
          opens = gsub(/\{/, "{", tmp)
          closes = gsub(/\}/, "}", tmp)
          if (opens > 0) {
            pending_cfg = 0
            cfg_depth = opens - closes
            if (cfg_depth > 0) {
              in_cfg_block = 1
            }
          }
          next
        }
        if (line ~ /\.unwrap\(\)|\.expect\(/) {
          print FILENAME ":" FNR ": " $0
        }
      }
    ' "${prod_rs_files[@]}")"
    if [ -n "$unwrap_hits" ]; then
      err "Forbidden production .unwrap()/.expect() found under crates/onecat-*/src/:"
      echo "$unwrap_hits" >&2
    else
      ok "Zero production .unwrap()/.expect() across crates/onecat-{kv,weights,vision,plan,models,engine,serve,cli}/src/"
    fi
  fi

  local bloat_fail=0
  if [ -d "$root/docs/assets" ]; then
    local png_bytes
    png_bytes="$(find "$root/docs/assets" -type f -iname '*.png' -exec ls -ln -- {} + 2>/dev/null | awk '{s += $5} END {print s + 0}')"
    if [ "$png_bytes" -gt 1048576 ]; then
      err "Legacy V1 PNG bloat found under docs/assets/ (${png_bytes} bytes > 1 MiB cap)"
      bloat_fail=1
    fi
  fi
  for legacy_gh in \
    "$root/.github/mergify.yml" \
    "$root/.github/scale-config.yml" \
    "$root/.github/CODEOWNERS"; do
    if [ -e "$legacy_gh" ]; then
      err "Legacy V1 GitHub config found: $legacy_gh"
      bloat_fail=1
    fi
  done
  if [ "$bloat_fail" -eq 0 ]; then
    ok "Zero legacy V1 PNG asset bloat or V1 GitHub zombie configs"
  fi

  # 18. Enforce ZERO internal cluster/host/NAS leaks in tracked public sources & docs.
  local leak_paths=()
  local lp
  for lp in crates csrc tools/v2 docker .github docs RELEASE.md SECURITY.md CONTRIBUTING.md; do
    if [ -e "$root/$lp" ]; then
      leak_paths+=("$lp")
    fi
  done
  for lp in "$root"/README*.md; do
    if [ -f "$lp" ]; then
      leak_paths+=("$(basename "$lp")")
    fi
  done
  if [ "${#leak_paths[@]}" -gt 0 ]; then
    local p_cluster="1cat"
    local p_dom_a="dx"
    local p_dom_b="1catai"
    local p_dom_c="com"
    local p_port="516"
    local p_nas="/mnt/"
    local leak_pat="${p_cluster}-cluster|${p_dom_a}\\.${p_dom_b}\\.${p_dom_c}|(^|[^0-9])${p_port}04([^0-9]|$)|${p_nas}(nas|shared)/"
    local leak_hits=""
    local scan_files=()
    if git -C "$root" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
      while IFS= read -r f; do
        [ -n "$f" ] || continue
        [ "$f" = "tools/v2/check_v2_hygiene.sh" ] && continue
        [ -f "$root/$f" ] || continue
        scan_files+=("$root/$f")
      done < <(git -C "$root" ls-files -- "${leak_paths[@]}")
    else
      local scan_roots=()
      for lp in "${leak_paths[@]}"; do
        scan_roots+=("$root/$lp")
      done
      while IFS= read -r f; do
        [ -n "$f" ] || continue
        scan_files+=("$f")
      done < <(find "${scan_roots[@]}" -type f ! -path '*/target/*' ! -path '*/build/*' ! -name 'check_v2_hygiene.sh' 2>/dev/null | sort)
    fi
    if [ "${#scan_files[@]}" -gt 0 ]; then
      leak_hits="$(printf '%s\0' "${scan_files[@]}" | xargs -0 grep -nHI -E "$leak_pat" 2>/dev/null || true)"
    fi
    if [ -n "$leak_hits" ]; then
      err "Internal cluster/host/NAS leak detected in tracked public files:"
      echo "$leak_hits" >&2
    else
      ok "Zero internal cluster/host/NAS leaks in tracked public sources and docs"
    fi
  fi

  # 19. Enforce ZERO production ModelFamily:: variant matches inside crates/onecat-engine/src/.
  if [ -d "$root/crates/onecat-engine/src" ]; then
    local mf_hits=""
    mf_hits="$(find "$root/crates/onecat-engine/src" -type f -name '*.rs' ! -name '*test*.rs' -print0 \
      | xargs -0 grep -nH 'ModelFamily::' 2>/dev/null || true)"
    if [ -n "$mf_hits" ]; then
      err "Forbidden ModelFamily:: branching leaked into crates/onecat-engine/src/:"
      echo "$mf_hits" >&2
    else
      ok "Zero production ModelFamily:: branching in crates/onecat-engine/src/"
    fi
  fi

  # 20. Enforce strict crate DAG: ONLY onecat-ops may directly depend on/import onecat-sys.
  if [ -d "$root/crates" ]; then
    local sys_hits=""
    sys_hits="$(find "$root/crates" \
      \( -path "$root/crates/target" -o -path "$root/crates/onecat-sys" -o -path "$root/crates/onecat-ops" \) -prune -o \
      -type f \( -name 'Cargo.toml' -o -name '*.rs' \) ! -path "$root/crates/Cargo.toml" -print0 \
      | xargs -0 grep -nH -E 'onecat[-_]sys' 2>/dev/null || true)"
    if [ -n "$sys_hits" ]; then
      err "Forbidden direct onecat-sys dependency/import outside onecat-ops:"
      echo "$sys_hits" >&2
    else
      ok "Strict crate DAG clean: ONLY onecat-ops directly depends on onecat-sys"
    fi
  fi

  # 21. Multi-arch backend orthogonality:
  #     - csrc/sm70/ must NEVER contain SM75/SM80/SM86 macros or references.
  #     - csrc/sm75/ must NEVER include/reference ../sm70/sm80/sm86, Volta m8n8k4, or Ampere cp.async/m16n8k16.
  #     - csrc/sm80/ must NEVER include/reference ../sm70/sm75/sm86 or Volta m8n8k4 PTX.
  #     - csrc/sm86/ must NEVER include/reference ../sm70/sm75/sm80 or Volta m8n8k4 PTX.
  #     - csrc/core/ must NEVER contain Volta m8n8k4 PTX or #include arch headers.
  #     - Upper Rust crates (models/engine/serve/kv/weights/vision) must NEVER hardcode arch features/branches.
  local ortho_fail=0
  if [ -d "$sm70" ]; then
    local sm70_leak
    sm70_leak="$(grep -rnE 'ONECAT_EXPERIMENTAL_SM86|ONECAT_SM86|lib1cat_sm86|\bsm86\b|\bSM86\b|ONECAT_SM80|lib1cat_sm80|\bsm80\b|\bSM80\b' "$sm70" 2>/dev/null || true)"
    local sm70_sm75_leak
    sm70_sm75_leak="$(grep -rnE 'ONECAT_SM75|csrc/sm75|\.\./sm75|lib1cat_sm75|\bsm75\b|\bSM75\b' "$sm70" 2>/dev/null | grep -vE '^[^:]+:[0-9]+:[[:space:]]*//' || true)"
    if [ -n "$sm70_sm75_leak" ]; then
      sm70_leak="${sm70_leak:+${sm70_leak}"$'\n'"}${sm70_sm75_leak}"
    fi
    if [ -n "$sm70_leak" ]; then
      err "Gate 21: SM75/SM80/SM86 macro/reference leaked into csrc/sm70/:"
      echo "$sm70_leak" >&2
      ortho_fail=1
    fi
  fi
  if [ -d "$sm75" ]; then
    local sm75_leak
    sm75_leak="$(grep -rnE '\.\./sm70|csrc/sm70|\.\./sm80|csrc/sm80|\.\./sm86|csrc/sm86|m8n8k4|ONECAT_SM70_MMA|cp\.async|m16n8k16' "$sm75" 2>/dev/null || true)"
    if [ -n "$sm75_leak" ]; then
      err "Gate 21: csrc/sm75/ references sibling arch or non-Turing Volta/Ampere PTX:"
      echo "$sm75_leak" >&2
      ortho_fail=1
    fi
  fi
  if [ -d "$sm80" ]; then
    local sm80_leak
    sm80_leak="$(grep -rnE '\.\./sm70|csrc/sm70|\.\./sm75|csrc/sm75|\.\./sm86|csrc/sm86|m8n8k4|ONECAT_SM70_MMA' "$sm80" 2>/dev/null || true)"
    if [ -n "$sm80_leak" ]; then
      err "Gate 21: csrc/sm80/ references csrc/sm70/sm75/sm86 or Volta m8n8k4 PTX:"
      echo "$sm80_leak" >&2
      ortho_fail=1
    fi
  fi
  if [ -d "$sm86" ]; then
    local sm86_leak
    sm86_leak="$(grep -rnE '\.\./sm70|csrc/sm70|\.\./sm75|csrc/sm75|\.\./sm80|csrc/sm80|m8n8k4|ONECAT_SM70_MMA' "$sm86" 2>/dev/null || true)"
    if [ -n "$sm86_leak" ]; then
      err "Gate 21: csrc/sm86/ references csrc/sm70/sm75/sm80 or Volta m8n8k4 PTX:"
      echo "$sm86_leak" >&2
      ortho_fail=1
    fi
  fi
  if [ -d "$core" ]; then
    local core_leak
    core_leak="$(grep -rnE 'm8n8k4|ONECAT_SM70_MMA|#include.*sm(70|75|80|86)' "$core" 2>/dev/null || true)"
    if [ -n "$core_leak" ]; then
      err "Gate 21: csrc/core/ contains Volta m8n8k4 PTX or arch header include:"
      echo "$core_leak" >&2
      ortho_fail=1
    fi
  fi
  local rust_arch_hits=""
  for c in onecat-models onecat-engine onecat-serve onecat-kv onecat-weights onecat-vision; do
    if [ -d "$root/crates/$c/src" ]; then
      local h
      h="$(grep -rnE 'feature[[:space:]]*=[[:space:]]*"[^"]*sm(75|80|86)|EXPERIMENTAL_SM(75|80|86)|SM(75|80|86)_MARLIN' "$root/crates/$c/src" --include='*.rs' 2>/dev/null || true)"
      [ -n "$h" ] && rust_arch_hits="${rust_arch_hits}${h}"$'\n'
    fi
  done
  if [ -n "$rust_arch_hits" ]; then
    err "Gate 21: Architecture-specific feature/branch leaked into upper Rust crates:"
    echo "$rust_arch_hits" >&2
    ortho_fail=1
  fi
  if [ "$ortho_fail" -eq 0 ]; then
    ok "Gate 21: Multi-arch backend orthogonality clean (csrc/core, csrc/sm70, csrc/sm75, csrc/sm80, csrc/sm86, upper crates)"
  fi
}

check_backend_symbols() {
  local root="$1"
  local build_dir="$2"
  local hdr_dir="$root/csrc/core/include/onecat"
  [ -d "$hdr_dir" ] || return 0
  command -v nm >/dev/null 2>&1 || return 0

  local expected_syms
  expected_syms="$(find "$hdr_dir" -maxdepth 1 -type f -name '*.h' ! -name 'compiled_runner.h' -print0 \
    | sort -z | xargs -0 awk '
      /^[[:space:]]*\/\// { next }
      /onecat_[A-Za-z0-9_]+[[:space:]]*\(/ {
        line = $0
        while (match(line, /onecat_[A-Za-z0-9_]+[[:space:]]*\(/)) {
          sym = substr(line, RSTART, RLENGTH)
          sub(/[[:space:]]*\($/, "", sym)
          print sym
          line = substr(line, RSTART + RLENGTH)
        }
      }' | sort -u)"

  while IFS= read -r -d '' lib; do
    local exported missing
    exported="$(nm -D --defined-only "$lib" 2>/dev/null | awk '{print $NF}' | grep '^onecat_' | sort -u || true)"
    missing="$(comm -23 <(printf '%s\n' "$expected_syms") <(printf '%s\n' "$exported"))"
    if [ -n "$missing" ]; then
      err "Gate 22: $(basename "$lib") missing exported C ABI symbol(s):"
      printf '%s\n' "$missing" | sed 's/^/    /' >&2
    else
      local cnt
      cnt="$(printf '%s\n' "$expected_syms" | grep -c '^onecat_' || true)"
      ok "Gate 22: $(basename "$lib") exports all $cnt mandatory C ABI symbols"
    fi
  done < <(find "$build_dir" -maxdepth 3 -name 'lib1cat_sm*.so' -type f -print0 2>/dev/null)
}

check_elf() {
  local build_dir="$1"
  local checked=0
  while IFS= read -r -d '' bin; do
    checked=$((checked + 1))
    local needed
    needed="$(readelf -d "$bin" 2>/dev/null | grep '(NEEDED)' || true)"
    if echo "$needed" | grep -qiE 'libtorch|libc10|libpython|libtorch_cpu|libtorch_cuda'; then
      err "Forbidden Torch/Python DT_NEEDED in $bin:"
      echo "$needed" | grep -iE 'libtorch|libc10|libpython' >&2
    else
      ok "ELF DT_NEEDED clean (0 libtorch, 0 libpython): $(basename "$bin")"
    fi
  done < <(find "$build_dir" -maxdepth 3 \( -name 'lib1cat_sm*.so*' -o -name 'onecat' -o -name 'test_*' \) -type f -executable -print0 2>/dev/null)

  if [ "$checked" -eq 0 ]; then
    err "No built v2 binaries found under $build_dir"
  fi
}

case "$MODE" in
  --check-source) check_source "$TARGET" ;;
  --check-elf)    check_elf "$TARGET" ;;
  --all)          check_source "$TARGET" ; check_elf "$BUILD_TARGET" ; check_backend_symbols "$TARGET" "$BUILD_TARGET" ;;
  *)
    echo "Usage: $0 [--check-source <repo_root> [--strict-fmt] | --check-elf <build_dir> | --all <repo_root> <build_dir> [--strict-fmt]]" >&2
    exit 2
    ;;
esac

if [ "$FAILS" -gt 0 ]; then
  echo "[v2-hygiene] FAILED with $FAILS violation(s)." >&2
  exit 1
fi
echo "[v2-hygiene] ALL CHECKS PASSED."
