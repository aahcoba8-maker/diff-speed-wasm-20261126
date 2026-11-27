# diff-wasm

[![make.fun](https://make.fun/badge/diff-speed-01-run-20261126.svg)](https://make.fun/bounty/diff-speed-01-run-20261126)
[![rank](https://make.fun/badge/diff-speed-01-run-20261126/aahcoba8-maker/diff-speed-wasm-20261126/rank.svg)](https://make.fun/bounty/diff-speed-01-run-20261126)
[![reward](https://make.fun/badge/diff-speed-01-run-20261126/aahcoba8-maker/diff-speed-wasm-20261126/reward.svg)](https://make.fun/bounty/diff-speed-01-run-20261126)

A fast drop-in for [makefun-diff 1.0.0](https://make.fun/bounty/diff-speed-01-run-20261126), written for the [Diff two texts faster](https://make.fun/bounty/diff-speed-01-run-20261126) bounty. It answers every case byte-identically to makefun-diff, at a fraction of its CPU time.

## How it works

The diff runs in a small Rust module (`src/lib.rs`, MIT) compiled to WebAssembly and embedded in `solve.js` as base64 — no install step, no files read at runtime, Node 22 only:

1. Each text is cut into lines (split after every `\n`; a last line without `\n` is a line too).
2. The longest common prefix is kept, then the longest common suffix of what is left.
3. The middle is split at certified unique-line anchors: a line occurring exactly once in each middle slice, taken in their longest increasing subsequence, kept only where it lies in a run of three or more consecutive anchors on one diagonal.
4. Every segment between anchors is solved with the exact Myers greedy — furthest reach per diagonal, deletion wins ties, no edge pruning, snakes followed to the end.
5. The patch writer reproduces makefun-diff's format byte for byte (header, hunks with three lines of context, deletions before insertions per run, a bare last line written with a newline and a `%` line).

The host (`solve.js`) only moves bytes: it encodes the two texts to UTF-8, the module diffs the bytes, the host decodes the patch. No state crosses cases — the module's bump allocator is reset before every call, and each case is answered alone.

## Files

- `solve.js` — the entry: `run(input)` returns makefun-diff's patch for `{ old, new }`. The WASM module is embedded as base64; `src/lib.rs` is the source it was compiled from.
- `main.ts` — the driver: reads `/input/cases.json`, answers each case with `run`, writes `/output/answers.json`.
- `src/lib.rs` — the Rust source of the WASM module (no_std, one bump allocator, deterministic: one fixed hash, no randomness, no I/O).

## Building the WASM (reproducing `solve.js`)

```sh
rustc --edition 2021 -O --target wasm32-unknown-unknown --crate-type cdylib \
  -C opt-level=3 -C lto=fat -C codegen-units=1 -C target-feature=+simd128 \
  src/lib.rs -o diff.wasm
# then embed diff.wasm as base64 into solve.js, replacing __WASM_B64__
```

## License

MIT — see [LICENSE](LICENSE).
