#!/bin/bash
# Loop4-HC Prompt-Split outside --serve: `--loop-prompt-split on` must change the --ids / --ids-file / --prompts runs the same way a request's
# loop_prompt_split=1 changes --serve.  Four greedy runs of one prompt with a Loop4-HC v3.0 adapter (no drafter, so both sides decode plainly):
#   cli_on   --ids-file F --gen N --loop-prompt-split on        serve_on   --serve, GEN N loop_prompt_split=1
#   cli_off  --ids-file F --gen N                               serve_off  --serve, GEN N loop_prompt_split=0
# Pass: cli_on == serve_on and cli_off == serve_off (token ids, over the tokens both made: serve stops at an EOS), and cli_on reports the split on.
# (Before the fix the CLI ignored the flag: cli_on == cli_off != serve_on.)  Whether on and off differ is printed, not required.
#
#   check_prompt_split_cli.sh ENGINE IDS_FILE GEN -- <engine args: --model ... --loop-adapter loop4hc_v30_....safetensors --loop-passes 3 ...>
set -euo pipefail
ENGINE=$1; IDS=$2; GEN=$3; shift 3; [ "${1:-}" = "--" ] && shift
OUT=${OUT:-$(mktemp -d)}
cli() {   # $1 = name, rest = extra flags
  local name=$1; shift
  "$ENGINE" "$@" --ids-file "$IDS" --gen "$GEN" "${ARGS[@]}" > "$OUT/$name.log" 2>&1 || { echo "$name: engine failed (log $OUT/$name.log)"; tail -5 "$OUT/$name.log"; exit 1; }
  grep -m1 '^ids:' "$OUT/$name.log" | sed 's/^ids: *//' | tr ' ' '\n' | grep -v '^$' > "$OUT/$name.ids"
}
serve() {   # $1 = name, $2 = loop_prompt_split value
  local name=$1 split=$2 ids
  ids=$(tr -d ' \n\r' < "$IDS")
  printf 'GEN %s temperature=0 loop_prompt_split=%s %s\nQUIT\n' "$GEN" "$split" "$ids" |
    "$ENGINE" --serve "${ARGS[@]}" > "$OUT/$name.out" 2> "$OUT/$name.log" || { echo "$name: engine failed (log $OUT/$name.log)"; tail -5 "$OUT/$name.log"; exit 1; }
  grep -q '^DONE' "$OUT/$name.out" || { echo "$name: no DONE"; grep '^ERR' "$OUT/$name.out" || true; exit 1; }
  grep '^T ' "$OUT/$name.out" | cut -d' ' -f2 > "$OUT/$name.ids"
}
same() {   # the tokens both runs made agree
  local n; n=$(( $(wc -l < "$1") < $(wc -l < "$2") ? $(wc -l < "$1") : $(wc -l < "$2") ))
  [ "$n" -gt 0 ] && cmp -s <(head -n "$n" "$1") <(head -n "$n" "$2")
}
ARGS=("$@")
cli cli_on --loop-prompt-split on
cli cli_off
serve serve_on 1
serve serve_off 0
rc=0
grep -q 'prompt split on' "$OUT/cli_on.log" && echo "ok   cli_on reports the split on" || { echo "FAIL cli_on does not report the split on"; rc=1; }
if same "$OUT/cli_on.ids" "$OUT/serve_on.ids"; then echo "ok   cli --loop-prompt-split on == serve loop_prompt_split=1 ($(wc -l < "$OUT/cli_on.ids") tokens)"; else echo "FAIL cli on != serve split"; rc=1; fi
if same "$OUT/cli_off.ids" "$OUT/serve_off.ids"; then echo "ok   cli default == serve loop_prompt_split=0"; else echo "FAIL cli off != serve uniform"; rc=1; fi
if cmp -s "$OUT/cli_on.ids" "$OUT/cli_off.ids"; then echo "note on and off made the same tokens on this prompt"; else echo "note on and off differ (expected: the split changes the prompt's state)"; fi
grep -h '^prompt 0' "$OUT/cli_on.log" "$OUT/cli_off.log" | sed 's/^/     /'
[ $rc -eq 0 ] && echo "PROMPT_SPLIT_CLI_OK" || echo "PROMPT_SPLIT_CLI_FAILED (logs in $OUT)"
exit $rc
