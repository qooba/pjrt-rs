# Testing against real TPU hardware

`cargo build`/`fmt`/`clippy` run in CI (see `.github/workflows/rust.yml`), but
nothing in CI executes tests or examples against a real PJRT plugin — there's
no TPU (or GPU) runner available to GitHub Actions. Before this doc, the
TPU-specific extensions (`TpuTopologyExtension`, `TpuExecutableExtension`)
had full Rust wrappers and unit tests, but every test used
`Api::empty_for_testing()` and manually-constructed mock structs — nothing
had ever called into a real `libtpu.so`. This doc is the reproducible
procedure used to close that gap, using a [Colab](https://colab.research.google.com/)
TPU runtime and [`google-colab-cli`](https://pypi.org/project/google-colab-cli/)
(`colab` on `PATH`) to drive it from a normal shell — no notebook required.

## What was verified

On a real `TPU v5 lite` (v5e-1), via `libtpu` from `jax[tpu]==0.11.1`
(`PJRT` API `v0.114` at runtime, vs. this repo's headers vendored from XLA
commit `72873a3...`, `PJRT` API `v0.90` — confirms PJRT's additive-minor-version
compatibility works in practice, not just in the spec):

- `cargo test --workspace --all-features` — **540/540 passed, 0 failed**
  (539 before the routing-strategy fix below; the new regression test adds one).
- `cargo run --example basic` / `compile_options` / `extension_discovery` — all
  correct: real compile+execute round trip, real memory stats, correct
  extension discovery (`TpuTopology: YES`, `TpuExecutable: YES`,
  `Megascale: YES`, platform reported as `TFRT TPU v5 lite`).
- `cargo run --example stub_extensions` — previously printed the
  `TpuTopology`/`TpuExecutable` extension API surface as text only (see the
  file's own comments: "requires a real TPU TopologyDescription" / "requires
  a real TPU serialized executable"). Now calls the real methods against a
  real `TopologyDescription` and a real serialized executable and prints
  real results.

One real bug found and fixed this way — **not reproducible with mocks**,
since it depends on the plugin returning a shorter string than the buffer
capacity: `TpuTopologyExtension::get_routing_strategy` truncated using
`args.routing_strategy_len.min(max_len)`, but `routing_strategy_len` is an
input-only buffer-capacity field in the real C struct (no separate
output-length field exists), so the plugin never updates it — the old code
always returned the *entire* requested buffer, trailing uninitialized bytes
included. A real plugin returned `"mesh"` followed by ~250 garbage bytes
before the fix (see `pjrt/src/tpu_topology_ext.rs`'s `get_routing_strategy`).

One error confirmed to be *expected*, not a bug: `get_core_program_abi_version`
returns `null function pointer: PJRT_TpuExecutable_GetCoreProgramAbiVersion`
against this real plugin. Checked directly against the XLA commit matching
this exact `libtpu` build
(`xla/pjrt/c/pjrt_c_api_tpu_executable_extension.h` at `dcf304bc5dca...`):
the field is `void* get_core_program_abi_version; // deprecated` there — this
repo's own vendored header (older commit `72873a3...`) still types it as a
real function pointer, so the wrapper correctly attempts the call and
correctly surfaces the resulting null pointer as an error rather than
panicking. `get_hlo_module_with_config` (present in both header versions)
works and is the apparent intended replacement.

## Reproducing this

Prerequisites: a Colab account with TPU access, and
`pip install google-colab-cli` (or `uvx`/`pipx`) authenticated once
interactively — see that package's own docs for the auth step. Everything
below runs from a normal shell via `colab exec`, not a notebook.

```bash
# 1. Start a TPU session.
colab new -s pjrt-rs-tpu --tpu v5e1

# 2. Install a libtpu build to test against. The version here is what was
#    used for this doc's numbers -- any matching jax[tpu]/libtpu pair works,
#    but pin one deliberately rather than floating on "whatever's latest":
#    a serialized-executable/ABI difference between the version you compile
#    the crate's headers against and the version you run against is exactly
#    the kind of thing this doc exists to catch.
echo 'import subprocess; subprocess.run(["uv", "pip", "install", "--system", \
  "jax[tpu]==0.11.1", "-f", \
  "https://storage.googleapis.com/jax-releases/libtpu_releases.html"], check=True)' \
  | colab exec -s pjrt-rs-tpu --timeout 120

# 3. Build prerequisites. Two gotchas hit directly, not assumed:
echo 'import subprocess
# clang/libclang-dev: needed by pjrt-sys/build.rs, which runs bindgen fresh
# at build time (bindings are not committed in this repo).
subprocess.run(["apt-get", "install", "-y", "clang", "libclang-dev"], check=True)
' | colab exec -s pjrt-rs-tpu --timeout 120

# protoc: Ubuntu 22.04's `apt install protobuf-compiler` gives 3.12.4 (2020),
# which fails prost_build with "This file contains proto3 optional fields,
# but --experimental_allow_proto3_optional was not set." -- proto3 optional
# fields didn't become default-on until protobuf 3.15. Don't apt-install it;
# download a current official release instead (25+ works; this doc used 36.0)
# -- this is also effectively what CI's `arduino/setup-protoc@v3` step does.
# A modern protoc's own bundled well-known types (google/protobuf/*.proto)
# are enough on their own -- no separate libprotobuf-dev/-I needed.
echo 'import subprocess
subprocess.run(["curl", "-sL", "-o", "/tmp/protoc.zip",
  "https://github.com/protocolbuffers/protobuf/releases/download/v36.0/protoc-36.0-linux-x86_64.zip"],
  check=True)
subprocess.run(["unzip", "-oq", "/tmp/protoc.zip", "-d", "/opt/protoc36"], check=True)
' | colab exec -s pjrt-rs-tpu --timeout 60

# Rust (nightly is only needed for `cargo fmt`'s unstable options -- stable
# is enough to build/test/run everything in this doc).
echo 'import subprocess; subprocess.run(
  "curl --proto \"=https\" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
  shell=True, check=True)' | colab exec -s pjrt-rs-tpu --timeout 150

# 4. Sync this repo to the session (colab exec only sends one file at a
#    time, not a whole tree).
tar czf /tmp/pjrt-rs-sync.tar.gz --exclude='target' --exclude='.git' .
colab upload /tmp/pjrt-rs-sync.tar.gz /content/pjrt-rs-sync.tar.gz -s pjrt-rs-tpu
echo 'import subprocess
subprocess.run(["mkdir", "-p", "/content/pjrt-rs"], check=True)
subprocess.run(["tar", "xzf", "/content/pjrt-rs-sync.tar.gz", "-C", "/content/pjrt-rs"], check=True)
' | colab exec -s pjrt-rs-tpu --timeout 60

# 5. Build, test, run -- PJRT_PLUGIN_PATH is this repo's own existing
#    plugin-selection mechanism (see AGENTS.md); nothing TPU-specific needed
#    beyond pointing it at libtpu.so. LIBTPU_INIT_ARGS below disables a
#    libtpu background diagnostics thread purely defensively (see a sibling
#    project's own investigation into a since-diagnosed-as-unrelated SIGSEGV
#    for why it's kept even though it wasn't the actual cause there); it did
#    not prove necessary for anything in this doc.
echo 'import subprocess, os
env = dict(os.environ)
env["PATH"] = "/opt/protoc36/bin:" + env["PATH"]
env["PJRT_PLUGIN_PATH"] = "/usr/local/lib/python3.13/dist-packages/libtpu/libtpu.so"
env["LIBTPU_INIT_ARGS"] = "--xla_tpu_enable_diagnostic_coordinator=false"
cargo = os.path.expanduser("~/.cargo/bin/cargo")
r = subprocess.run([cargo, "test", "--workspace", "--all-features"],
                    cwd="/content/pjrt-rs", capture_output=True, text=True, env=env)
print(r.stdout, r.stderr)  # capture_output=True: colab exec only surfaces
                           # what Python itself prints, not a raw subprocess
                           # inheriting stdout/stderr directly.
' | colab exec -s pjrt-rs-tpu --timeout 300

# 6. Always stop the session when done -- this is the number one cost
#    control step for TPU work.
colab stop -s pjrt-rs-tpu
```

## Why this can't just be a CI job

GitHub Actions has no TPU (or GPU) runners, and Colab sessions are
interactive/billed, not something to spin up per-PR automatically. This
doc is a manual, periodically-rerun verification procedure, not a
replacement for the `build`/`fmt`/`clippy` CI jobs — rerun it after changes
that touch the TPU extensions specifically, or after bumping the vendored
XLA/PJRT headers (`vendor_pjrt.sh`).
