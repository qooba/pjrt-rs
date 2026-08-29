//! Full-pipeline benchmark: compile MLIR + load, then time repeated
//! host->device transfer + execute + device->host transfer.
//!
//! Same kernel and shape (128x768 f32 elementwise add) as the `pjrt` crate's
//! own benchmark in the sibling `tpu-rs` project, for a direct comparison --
//! see that project's README.md ("Phase 3" section) for the Python/JAX and
//! hand-rolled-Rust-wrapper numbers this is meant to sit next to.
//!
//! Methodology note, found while writing this: `pjrt`'s `Buffer` has no
//! `Clone`, and `LoadedExecutable::execution` takes its `ExecutionInputs` by
//! value -- `call_execute` moves the input `Buffer`s in and only extracts
//! raw pointers via `buffer_ptrs(&self)` before they're dropped (destroying
//! the device buffers) at the end of the call. There is currently no way to
//! execute the same already-uploaded buffers a second time. This benchmark
//! is written around that constraint rather than fighting it: each timed
//! iteration re-uploads fresh host data, executes, and reads the result
//! back -- compile+load happen once, outside the loop, as setup. This is a
//! *different* measurement than tpu-rs's own benchmark (which uploads once
//! and times execute+readback only) -- not apples-to-apples with those
//! numbers without accounting for the extra ~768 KiB host->device transfer
//! this one includes every iteration.
//!
//! To run:
//! ```
//! export PJRT_PLUGIN_PATH=/path/to/libtpu.so
//! cargo run --release --example tpu_benchmark -- [num_iters]
//! ```
//! Prints a `pjrt-rs,plain,<iters>,<median_ms>,<min_ms>,<max_ms>` line to
//! stdout, matching the shape tpu-rs's own benchmark.rs/benchmark_python.py
//! print, for easy diffing.

use std::time::Instant;

use pjrt::ProgramFormat::MLIR;
use pjrt::{self, Client, HostBuffer, LoadedExecutable, Result};

const CODE: &[u8] = include_bytes!("prog_add_f32.mlir");
const N_ROWS: usize = 128;
const HIDDEN_SIZE: usize = 768;
const WARMUP: usize = 10;

/// xorshift64 -- no external RNG dependency; the benchmark only needs
/// plausible float data, not any particular distribution.
fn random_data(seed: u64, len: usize) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E3779B97F4A7C15);
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as i32 as f32) / (i32::MAX as f32)
        })
        .collect()
}

fn dims() -> Vec<i64> {
    vec![N_ROWS as i64, HIDDEN_SIZE as i64]
}

fn main() -> Result<()> {
    let plugin_path = std::env::var("PJRT_PLUGIN_PATH")
        .expect("PJRT_PLUGIN_PATH environment variable must be set");
    let num_iters: usize = std::env::args()
        .nth(1)
        .map(|s| s.parse().expect("num_iters must be an integer"))
        .unwrap_or(200);

    let api = pjrt::plugin(&plugin_path).load()?;
    let client = Client::builder(&api).build()?;
    println!("platform_name = {}", client.platform_name()?);

    let program = pjrt::Program::new(MLIR, CODE);
    let loaded_executable = LoadedExecutable::builder(&client, &program).build()?;

    // One-time correctness spot check (same convention as basic.rs /
    // compile_options.rs: print and eyeball, not a per-iteration assertion).
    let a_data = random_data(1, N_ROWS * HIDDEN_SIZE);
    let b_data = random_data(2, N_ROWS * HIDDEN_SIZE);
    let expected: Vec<f32> = a_data.iter().zip(&b_data).map(|(a, b)| a + b).collect();

    let a = HostBuffer::from_data(a_data, Some(dims()), None);
    let b = HostBuffer::from_data(b_data, Some(dims()), None);
    let buf_a = a.to_sync(&client).copy()?;
    let buf_b = b.to_sync(&client).copy()?;
    let result = loaded_executable.execution([buf_a, buf_b]).run_sync()?;
    let output: HostBuffer = result[0][0].to_host_sync(None)?;
    let HostBuffer::F32(typed) = &output else {
        panic!("expected F32 output, got {output:?}");
    };
    let max_diff = typed
        .data()
        .iter()
        .zip(&expected)
        .map(|(got, want)| (got - want).abs())
        .fold(0f32, f32::max);
    println!("correctness check: max diff = {max_diff:.3e}");
    assert!(max_diff < 1e-5, "output does not match reference");

    // Warmup -- same convention as tpu-rs's benchmarks: time steady-state,
    // not first-call overhead (any plugin-side lazy init, allocator
    // warmup, etc.).
    for _ in 0..WARMUP {
        let a = HostBuffer::from_data(random_data(1, N_ROWS * HIDDEN_SIZE), Some(dims()), None);
        let b = HostBuffer::from_data(random_data(2, N_ROWS * HIDDEN_SIZE), Some(dims()), None);
        let buf_a = a.to_sync(&client).copy()?;
        let buf_b = b.to_sync(&client).copy()?;
        let result = loaded_executable.execution([buf_a, buf_b]).run_sync()?;
        let _: HostBuffer = result[0][0].to_host_sync(None)?;
    }

    let mut times_ms = Vec::with_capacity(num_iters);
    for _ in 0..num_iters {
        // Data generation happens before the timer starts -- we're timing
        // the PJRT pipeline (host->device, execute, device->host), not CPU
        // random-number generation.
        let a_data = random_data(1, N_ROWS * HIDDEN_SIZE);
        let b_data = random_data(2, N_ROWS * HIDDEN_SIZE);

        let start = Instant::now();
        let a = HostBuffer::from_data(a_data, Some(dims()), None);
        let b = HostBuffer::from_data(b_data, Some(dims()), None);
        let buf_a = a.to_sync(&client).copy()?;
        let buf_b = b.to_sync(&client).copy()?;
        let result = loaded_executable.execution([buf_a, buf_b]).run_sync()?;
        let _: HostBuffer = result[0][0].to_host_sync(None)?;
        times_ms.push(start.elapsed().as_secs_f64() * 1e3);
    }

    times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = times_ms[times_ms.len() / 2];
    let min = times_ms[0];
    let max = times_ms[times_ms.len() - 1];
    println!("pjrt-rs,plain,{num_iters},{median:.4},{min:.4},{max:.4}");
    println!(
        "pjrt-rs (compile+load once; host->device+execute+device->host per call): \
         median={median:.4}ms min={min:.4}ms max={max:.4}ms over {num_iters} calls \
         (after {WARMUP} warmup)"
    );

    Ok(())
}
