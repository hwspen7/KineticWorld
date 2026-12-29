"""Modular live pipeline components extracted from src/kineticworld/cli/capture.py."""

from kineticworld.runtime.pipeline.adaptive import (
    AdaptiveConfig,
    AdaptiveLevel,
    AdaptiveRuntimeController,
    RuntimeControlMode,
)
from kineticworld.runtime.pipeline.builders import (
    build_geometry_source,
    build_mover_fixer,
    build_painter,
    build_refiner,
    build_scene_addons,
    build_stabilizers,
    build_streaming_map,
)
from kineticworld.runtime.pipeline.camera_rig import CameraController, apply_drone_occlusion
from kineticworld.runtime.pipeline.causal import (
    CausalDataView,
    CausalEnforcer,
    CausalInputSnapshot,
    CausalViolationError,
    seal_immutable_array,
)
from kineticworld.runtime.pipeline.composer import RenderState, SceneComposer
from kineticworld.runtime.pipeline.geometry_worker import (
    GeometryUpdater,
    drain_pending_geo,
    step_geo_scheduler,
)
from kineticworld.runtime.pipeline.lifecycle import (
    FaultCategory,
    FaultRecord,
    FaultSupervisor,
    RuntimeLifecycle,
    RuntimeState,
    classify_exception,
    is_unrecoverable_cuda_error,
)
from kineticworld.runtime.pipeline.recorder import (
    AsyncWorldTickSaver,
    FrameRecorder,
    dump_offline_tick,
    finalize_run,
    save_final_world,
    save_tick_world,
    save_training_pair,
)
from kineticworld.runtime.pipeline.refinement import PostRefiner
from kineticworld.runtime.pipeline.scheduler import (
    DeadlineGeometryScheduler,
    SchedulerConfig,
    SchedulerPolicy,
)
from kineticworld.runtime.pipeline.snapshot import (
    CompletionSnapshot,
    GroundMosaicSnapshot,
    SceneSnapshot,
    SkyPanoramaSnapshot,
    VehicleBoxesSnapshot,
    validate_scene_snapshot,
)
from kineticworld.runtime.pipeline.telemetry import RuntimeTelemetry, cpu_rss_peak_mib
from kineticworld.runtime.pipeline.transaction import (
    MapTransaction,
    TransactionConflictError,
    TransactionError,
    TransactionState,
)
from kineticworld.runtime.pipeline.types import (
    AsyncGeoBuffer,
    FrameContext,
    FrameGeometry,
    SceneAddons,
)
from kineticworld.runtime.pipeline.versioning import (
    CudaEventError,
    PublishDecision,
    SceneVersionManager,
    SnapshotLease,
)

__all__ = [
    "AdaptiveConfig",
    "AdaptiveLevel",
    "AdaptiveRuntimeController",
    "AsyncGeoBuffer",
    "AsyncWorldTickSaver",
    "RuntimeControlMode",
    "CameraController",
    "CausalDataView",
    "CausalEnforcer",
    "CausalInputSnapshot",
    "CausalViolationError",
    "CompletionSnapshot",
    "CudaEventError",
    "DeadlineGeometryScheduler",
    "FaultCategory",
    "FaultRecord",
    "FaultSupervisor",
    "FrameContext",
    "FrameGeometry",
    "FrameRecorder",
    "GeometryUpdater",
    "GroundMosaicSnapshot",
    "MapTransaction",
    "PostRefiner",
    "PublishDecision",
    "RenderState",
    "RuntimeLifecycle",
    "RuntimeState",
    "RuntimeTelemetry",
    "SceneAddons",
    "SceneComposer",
    "SceneSnapshot",
    "SceneVersionManager",
    "SchedulerConfig",
    "SchedulerPolicy",
    "SkyPanoramaSnapshot",
    "SnapshotLease",
    "TransactionConflictError",
    "TransactionError",
    "TransactionState",
    "VehicleBoxesSnapshot",
    "apply_drone_occlusion",
    "build_geometry_source",
    "build_mover_fixer",
    "build_painter",
    "build_refiner",
    "build_scene_addons",
    "build_stabilizers",
    "build_streaming_map",
    "classify_exception",
    "cpu_rss_peak_mib",
    "drain_pending_geo",
    "dump_offline_tick",
    "finalize_run",
    "is_unrecoverable_cuda_error",
    "save_final_world",
    "save_tick_world",
    "save_training_pair",
    "seal_immutable_array",
    "step_geo_scheduler",
    "validate_scene_snapshot",
]
