"""TensorRT backend.

Only importable on nodes with the ``tensorrt`` wheel and a CUDA device.
The Ray scheduler pins jobs for GPU targets to nodes advertising the matching
hardware resource label, so this module is exercised exactly where it can run.
"""

from __future__ import annotations

import numpy as np
import tensorrt as trt

from ..config import CompilationTarget, Precision
from .base import CompilationError, CompiledArtifact, CompilerBackend, EngineHandle

_LOGGER = trt.Logger(trt.Logger.WARNING)


class _TrtEngine(EngineHandle):
    def __init__(self, engine: "trt.ICudaEngine"):
        import pycuda.autoinit  # noqa: F401  (creates the CUDA context)

        self._engine = engine
        self._context = engine.create_execution_context()

    def infer(self, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        import pycuda.driver as cuda

        stream = cuda.Stream()
        outputs: dict[str, np.ndarray] = {}
        device_allocs = []
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            mode = self._engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                host = np.ascontiguousarray(feeds[name])
                self._context.set_input_shape(name, host.shape)
            else:
                shape = tuple(self._context.get_tensor_shape(name))
                dtype = trt.nptype(self._engine.get_tensor_dtype(name))
                host = np.empty(shape, dtype=dtype)
                outputs[name] = host
            dev = cuda.mem_alloc(host.nbytes)
            device_allocs.append((name, host, dev, mode))
            self._context.set_tensor_address(name, int(dev))

        for name, host, dev, mode in device_allocs:
            if mode == trt.TensorIOMode.INPUT:
                cuda.memcpy_htod_async(dev, host, stream)
        self._context.execute_async_v3(stream.handle)
        for name, host, dev, mode in device_allocs:
            if mode == trt.TensorIOMode.OUTPUT:
                cuda.memcpy_dtoh_async(host, dev, stream)
        stream.synchronize()
        return outputs


class TensorRTBackend(CompilerBackend):
    name = "tensorrt"

    def version(self) -> str:
        return f"trt-{trt.__version__}"

    def compile(self, onnx_bytes: bytes, target: CompilationTarget) -> CompiledArtifact:
        builder = trt.Builder(_LOGGER)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, _LOGGER)
        if not parser.parse(onnx_bytes):
            errs = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise CompilationError(f"ONNX parse failed: {errs}")

        config = builder.create_builder_config()
        opts = dict(target.options)
        workspace_mb = int(opts.get("workspace_mb", "2048"))
        config.set_memory_pool_limit(
            trt.MemoryPoolType.WORKSPACE, workspace_mb << 20
        )

        if target.precision is Precision.FP16:
            if not builder.platform_has_fast_fp16:
                raise CompilationError(f"{target.profile.name}: no fast fp16 support")
            config.set_flag(trt.BuilderFlag.FP16)
        elif target.precision is Precision.INT8:
            if not builder.platform_has_fast_int8:
                raise CompilationError(f"{target.profile.name}: no fast int8 support")
            config.set_flag(trt.BuilderFlag.INT8)
            # Without a calibration cache TRT falls back to per-tensor dynamic
            # ranges; callers provide calibration via target options in prod.

        # Optimization profile for dynamic batch dims, if any.
        profile = builder.create_optimization_profile()
        dynamic = False
        for i in range(network.num_inputs):
            tensor = network.get_input(i)
            shape = list(tensor.shape)
            if -1 in shape:
                dynamic = True
                max_batch = int(opts.get("max_batch", "32"))
                mins = [1 if d == -1 else d for d in shape]
                opt = [max(1, max_batch // 2) if d == -1 else d for d in shape]
                maxs = [max_batch if d == -1 else d for d in shape]
                profile.set_shape(tensor.name, mins, opt, maxs)
        if dynamic:
            config.add_optimization_profile(profile)

        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise CompilationError(f"TRT build failed for {target.describe()}")

        return CompiledArtifact(
            engine_bytes=bytes(serialized),
            metadata={
                "backend": self.name,
                "backend_version": self.version(),
                "target": target.describe(),
                "precision": target.precision.value,
                "hardware": target.profile.name,
                "sm_arch": target.profile.sm_arch,
            },
        )

    def load(self, engine_bytes: bytes, metadata: dict) -> EngineHandle:
        runtime = trt.Runtime(_LOGGER)
        engine = runtime.deserialize_cuda_engine(engine_bytes)
        if engine is None:
            raise CompilationError("failed to deserialize TensorRT engine")
        return _TrtEngine(engine)
