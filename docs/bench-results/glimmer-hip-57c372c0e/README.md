# Unified Glimmer HIP greedy token check, 2026-12-20

The tested source was recorded as 57c372c0e8b5d262b64b99c4d4c198323f17d2c2. The first trial ran before the commit was recorded. These results apply to that source only. No speed comparison was made.

Linux gfx1030, ROCm 7.13.0a20260515, Release, HIP enabled, CUDA disabled, STRATA_BUILD_GLIMMER and STRATA_MUSE_CPU_FFN enabled. Use the unified strata-glimmer binary with Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf. The draft is dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf.

Both runs used MUSE_HOST_EMBED=1, MUSE_HIP_Q4=1, OMP_NUM_THREADS=12 and these common arguments:

```sh
--serve --model "$MODEL" --max-context 131072 --kv q8 --tier-hot 38
```

- DFlash used MUSE_PREFILL_DUTY=70 with `--chunk 128 --draft "$DRAFT" --draft-tokens 4` and a CPU vision projector.
- Plain HIP used MUSE_PREFILL_DUTY=25 with `--chunk 64` and no draft.

The harness sent `GEN N temperature=0 cache_prompt=1 IDS` over stdin with comma-separated prompt IDs and N set to the reference output length. For each case, all returned token IDs from both modes equaled the saved reference array. Both tool replies passed the strict single ATEM list_directory syntax check. The tool was not executed by this check.

Sanitized protocol excerpt (times omitted). Columns are mode, case, generated, input, finish, proposed, accepted and cached.

```text
draft code   64  20 length 61 47 0
draft prose  64  20 length 72 45 1
draft tool   72 689 stop   57 57 0
plain code   64  20 length  0  0 0
plain prose  64  20 length  0  0 1
plain tool   72 689 stop    0  0 0
```

[matches.json](matches.json) records SHA-256 of each output array encoded as compact JSON with no whitespace or trailing newline. The original prompts and model files are outside this record, so hashes allow comparison but cannot reproduce the entire run alone.

The longest completed input was 689 tokens. Both 2,304-token attempts stopped at thermal guards. The first threshold was 96 °C across sensors with no sensor recorded. The second stopped at junction 91 °C, edge 62 °C and memory 56 °C. Its 45.66 seconds cover the whole service run including earlier cases. The 131,072-token capacity was only configured. A vision request reached its output cap without a complete answer. No long-context or vision pass.

Prepared with OpenAI Codex.
