"""Modular live pipeline components extracted from src/reality_view/cli/capture.py."""

from reality_view.runtime.pipeline.adaptive import (
    AdaptiveConfig,
    AdaptiveLevel,
    AdaptiveRuntimeController,
    RuntimeControlMode,
)
from reality_view.runtime.pipeline.builders import (
    build_geometry_source,
    build_mover_fixer,
    build_painter,
    build_refiner,
    build_scene_addons,
    build_stabilizers,
    build_streaming_map,
)
from reality_view.runtime.pipeline.camera_rig import CameraController, apply_drone_occlusion
from reality_view.runtime.pipeline.causal import (
    CausalDataView,
    CausalEnforcer,
    CausalInputSnapshot,
    CausalViolationError,
    seal_immutable_array,
)
from reality_view.runtime.pipeline.composer import RenderState, SceneComposer
from reality_view.runtime.pipeline.geometry_worker import (
    GeometryUpdater,
    drain_pending_geo,
    step_geo_scheduler,
)
from reality_view.runtime.pipeline.lifecycle import (
    FaultCategory,
    FaultRecord,
    FaultSupervisor,
    RuntimeLifecycle,
    RuntimeState,
    classify_exception,
    is_unrecoverable_cuda_error,
)
from reality_view.runtime.pipeline.recorder import (
    AsyncWorldTickSaver,
    FrameRecorder,
    dump_offline_tick,
    finalize_run,
    save_final_world,
    save_tick_world,
    save_training_pair,
)
from reality_view.runtime.pipeline.refinement import PostRefiner
from reality_view.runtime.pipeline.scheduler import (
    DeadlineGeometryScheduler,
    SchedulerConfig,
    SchedulerPolicy,
)
from reality_view.runtime.pipeline.snapshot import (
    CompletionSnapshot,
    GroundMosaicSnapshot,
    SceneSnapshot,
    SkyPanoramaSnapshot,
    VehicleBoxesSnapshot,
    validate_scene_snapshot,
)
from reality_view.runtime.pipeline.telemetry import RuntimeTelemetry, cpu_rss_peak_mib
from reality_view.runtime.pipeline.transaction import (
    MapTransaction,
    TransactionConflictError,
    TransactionError,
    TransactionState,
)
from reality_view.runtime.pipeline.types import (
    AsyncGeoBuffer,
    FrameContext,
    FrameGeometry,
    SceneAddons,
)
from reality_view.runtime.pipeline.versioning import (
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
