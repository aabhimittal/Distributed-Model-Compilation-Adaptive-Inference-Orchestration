# FORGE — Distributed Model Compilation & Adaptive Inference Orchestration

FORGE treats TensorRT/ONNX engine compilation as a **distributed build
system** (think Bazel, but for neural network compilation) instead of a
sequential CLI step, and turns the precision/latency tradeoff into a
**per-request routing decision** instead of a compile-time lock-in.

Built on **Ray** (distributed execution), **TensorRT** (compilation target),
and **ONNX** (model IR).

## The problem

The standard ONNX → TensorRT pipeline has a bottleneck nobody has cleanly
solved:

- **Compilation is serial and slow** — minutes to hours per engine for large
  models.
- **Engines are hardware-specific** — an engine built on an A100 is invalid
  on a T4 or H100. New GPU SKU? Recompile.
- **The precision tradeoff is baked in** — INT8 vs FP16 vs FP32 is chosen at
  build time. SLA changed at 2am? Recompile.

You don't run `gcc` once per optimization level and pick later — but with
inference engines, that's exactly what you *want* to do, because the right
variant depends on runtime conditions (latency budget, load, accuracy floor).

## The FORGE model

Submit an ONNX model once. FORGE expands the **build matrix**
(model × hardware profile × precision), subtracts everything already in the
content-addressed cache, and fans the remaining compilation jobs out across
your Ray cluster — each job pinned to a node with the right GPU, because TRT
engines are only valid on the architecture that built them. At serving time,
an adaptive router picks the best cached engine **per request**, using live
telemetry.

```mermaid
flowchart LR
    M[ONNX model] --> P[Planner<br/>matrix expansion + cache dedup]
    P -->|jobs| R{Ray fan-out}
    R --> W1[Worker · T4<br/>fp16 / int8 / fp32]
    R --> W2[Worker · A100<br/>fp16 / int8 / fp32]
    R --> W3[Worker · H100<br/>fp16 / int8 / fp32]
    W1 --> C[(Content-addressed<br/>engine cache)]
    W2 --> C
    W3 --> C
    C --> AR[Adaptive router]
    Q[Request<br/>latency budget + accuracy floor] --> AR
    AR -->|best engine now| E[Inference]
    E -->|latency telemetry| AR
```

### What's novel here

1. **Compilation as a distributed computation graph.** Every
   (hardware, precision) cell is an independent Ray task with custom-resource
   placement (`forge_hw_t4`, `forge_hw_a100`, …), so a 12-variant build takes
   one engine's build time, not twelve.
2. **Content-addressed engine cache.** Cache key =
   `hash(model bytes, hardware fingerprint, precision, builder options,
   backend version)`. Unchanged models are cluster-wide cache hits; bumping
   TensorRT invalidates exactly the engines it affects. The cache directory is
   shareable (NFS/object store), so one node's build serves the whole fleet.
3. **The precision knob moves to query time.** All variants exist already, so
   the router answers "most accurate engine that fits this request's latency
   budget *right now*" with EWMA latency + in-flight load per engine. SLA
   changes, traffic spikes, and degraded-accuracy fallbacks are routing
   decisions, not rebuilds.
4. **Engines are gated, not trusted.** Reduced precision can silently break a
   model — fp16 overflows to inf past ~65504, int8 craters on outlier-heavy
   weights — and the build succeeds anyway. FORGE runs every engine through a
   golden-input battery against the fp32 reference (scale-invariant relative
   error + cosine similarity + finiteness) and **quarantines** failures in
   the shared cache: every router drops them on its next refresh, and traffic
   falls back to the most accurate healthy variant automatically.
5. **Speculative, tiered builds.** `build_async` returns immediately: serve
   through whatever tier is already cached (an ORT engine builds in seconds)
   while the expensive TRT matrix compiles behind live traffic; routers
   hot-swap to better engines as they land — the same trick JIT runtimes use,
   applied to model compilation.

## Quickstart

```bash
pip install -e ".[dev]"        # numpy, onnx, onnxruntime, ray, pytest
python examples/quickstart.py  # runs end-to-end on a laptop, no GPU needed
```

```python
from forge import Forge, Precision

forge = Forge(cache_root="/mnt/forge-cache", executor="ray")
model = forge.register("resnet50.onnx")

# Fan the whole build matrix out across the cluster.
report = forge.build(model.model_id, hardware=["t4", "a100", "h100"])
print(report.summary())

# Precision/latency is now a per-request decision:
router = forge.router(model.model_id)
fast    = router.infer(feeds, latency_budget_ms=5)          # likely int8
best    = router.infer(feeds, min_precision=Precision.FP32) # accuracy floor
```

Or via the CLI:

```bash
forge targets                                   # list hardware profiles
forge plan  model.onnx --hardware t4 a100       # dry-run the build matrix
forge build model.onnx                          # parallel compile, all targets
forge validate model.onnx                       # accuracy-gate every engine
forge bench model.onnx --budget-ms 5 --requests 200
```

### Cluster setup

Nodes advertise the hardware they carry as Ray custom resources; FORGE pins
compilation jobs to matching nodes:

```bash
# on each T4 node
ray start --address=<head> --resources='{"forge_hw_t4": 1}'
```

Routers can run as Ray actors colocated with the serving fleet:

```python
from forge.router import as_ray_actor
RouterActor = as_ray_actor(num_cpus=1)
router = RouterActor.remote(model.sha256, "/mnt/forge-cache")
result = ray.get(router.infer.remote(feeds, latency_budget_ms=10))
```

## Backends

| Backend | When | What it does |
|---|---|---|
| `TensorRTBackend` | GPU targets, `tensorrt` installed | Real TRT builder: fp16/int8 builder flags, workspace config, optimization profiles for dynamic shapes |
| `OnnxRuntimeBackend` | CPU targets, dev machines, CI | Real precision transforms — fp16 weight cast, int8 dynamic quantization, offline graph optimization — so the entire distributed pipeline runs anywhere |

The portable backend is not a mock: engines it produces are genuinely
different artifacts per precision (a model's fp16 engine is ~half the bytes of
fp32) and execute through ONNX Runtime. That's what makes FORGE's
orchestration layer fully testable without NVIDIA hardware — the CI suite,
including Ray fan-out and strict-placement failure modes, runs on a plain
Linux box.

## Architecture

```
forge/
├── config.py        # Precision, HardwareProfile, CompilationTarget, TargetCatalog
├── registry.py      # content-addressed ONNX model registry
├── planner.py       # build matrix -> jobs, cache dedup, poison-job quarantine
├── cache.py         # content-addressed engine cache (atomic, checksummed,
│                    #   self-healing, LRU-bounded, shareable)
├── executor.py      # RayExecutor / LocalExecutor, sync + async (speculative)
├── backends/
│   ├── base.py      # CompilerBackend / EngineHandle abstraction
│   ├── trt_backend.py   # TensorRT builder + CUDA execution
│   └── ort_backend.py   # portable ONNX Runtime compilation path
├── validation.py    # golden-input accuracy gates + engine quarantine
├── telemetry.py     # per-engine EWMA latency + in-flight load
├── policies.py      # latency-budget / fastest / accuracy-first / exploring
├── router.py        # AdaptiveRouter (+ Ray actor wrapper)
├── orchestrator.py  # Forge facade (build, build_async, validate, router)
└── cli.py           # forge targets|plan|build|validate|bench
```

Key design decisions:

- **Jobs are pure functions** `(model bytes, target) -> engine bytes`,
  published to the cache with atomic rename. Two workers racing to build the
  same token both succeed — content addressing makes either artifact valid.
- **The planner double-subtracts**: once at plan time, and each worker
  re-checks the cache before compiling, so concurrent builds of the same model
  across orchestrators never duplicate work.
- **The cache is hostile-environment-ready**: every artifact carries its
  SHA-256; a corrupted entry (torn NFS write) is detected on read, evicted,
  and transparently recompiled by the next plan. With `max_cache_bytes` set,
  least-recently-used engines are evicted to stay under the cap.
- **Poison jobs are quarantined**: a model that persistently fails compilation
  (bad export, truncated upload) stops being retried after `max_failures`
  attempts — the failure memory lives in the shared cache, so every
  orchestrator sees it. `force=True` clears it after a fix.
- **Cold-start priors + bounded exploration**: unobserved engines get
  pessimistic latency priors ordered by precision, and the `exploring` policy
  probes cold engines deterministically (every Nth request) so telemetry
  warms up without inverting accuracy ordering or exceeding 1/N of traffic.
- **Graceful degradation**: an unmeetable latency budget routes to the fastest
  engine rather than failing the request; missing hardware fails fast at
  scheduling time under `strict_placement=True`; a NaN request or empty batch
  is served, not crashed on.

## Tests

```bash
pytest tests/ -v
```

74 tests cover the registry, cache atomicity/integrity/eviction, planner
dedup/invalidation/quarantine, per-precision compilation numerics, accuracy
gates (including fp16-overflow quarantine and fallback), routing policies
(budget, floor, load shifting, exploration), speculative builds, telemetry
feedback, and full Ray integration (distributed fan-out, strict placement
failure, router-as-actor).

`tests/test_industrial_edge_cases.py` is a dedicated battery of production
failure modes: torn writes on shared storage, poison models that crash the
builder, orchestrator stampedes on one cache, batch-0 / NaN / oversized
traffic, and in-flight leak checks after failed requests.

## License

MIT — see [LICENSE](LICENSE).
