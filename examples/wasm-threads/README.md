# Threaded wasm build

`parallel_for_chunks` runs sequentially in the default `wasm32-unknown-unknown` build. The opt-in
`threads` feature builds for `wasm32-wasip1-threads` and runs the same work on a pool of Node workers
that share one memory. Output is pixel-identical for any thread count.

## Build

```sh
rustup target add wasm32-wasip1-threads
RUSTFLAGS="-C target-feature=+simd128 -C link-arg=--max-memory=4294967296 -C link-arg=--initial-memory=1073741824" \
  cargo build --release --target wasm32-wasip1-threads -p jolteon-wasm --features threads
# -> target/wasm32-wasip1-threads/release/jolteon_wasm.wasm
```

A large initial memory (1 GiB here) matters: growing a shared memory while worker threads are running
crashed at 16-32 threads in our tests.

## Run

```sh
node examples/wasm-threads/render.mjs target/wasm32-wasip1-threads/release/jolteon_wasm.wasm \
  examples/studio_showcase_pt.jolt out.png --threads 8
```

- `wasi.mjs`: the few WASI preview1 imports the build uses, plus a reader for the module's memory limits.
- `pool.mjs` / `worker.mjs`: `wasi.thread-spawn` on a pool of `worker_threads` workers. Workers stay alive
  between parallel regions, so a render does not pay for thread start-up after the first one.
- `render.mjs`: `instantiate(wasm, threads)` then `jolteon_set_threads(n)`; also works with the
  single-thread build.
