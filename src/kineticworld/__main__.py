"""Unified command entry point; GPU dependencies load only for selected commands."""

from importlib import import_module
import argparse
import sys

COMMANDS = {
    "capture": ("cli.capture", "Run native reconstruction"),
    "export": ("cli.export", "Capture or export four result videos"),
    "download-av2": ("data.download_av2", "Download an Argoverse 2 sensor log"),
    "view-world": ("cli.view_world", "Optional native interactive world preview"),
    "view-data": ("cli.view_data", "Inspect input camera data"),
    "export-world": ("cli.export_world", "Export a world as a PLY point cloud"),
    "fly-map": ("cli.fly_map", "Render a map fly-through"),
    "render-showcase": ("cli.render_showcase", "Render selected offline visualization modes"),
    "capture-showcase": ("cli.capture_showcase", "Capture a dataset for offline visualization"),
    "thermal-supervisor": ("cli.thermal_supervisor", "Monitor thermal limits"),
    "evaluate": ("evaluation", "Run performance and quality tools"),
    "train": ("training", "Run dataset preparation or model training"),
}
EVALUATION = {
    "bench-chunk-streaming": "bench_chunk_streaming",
    "bench-cuda-kernels": "bench_cuda_kernels",
    "bench-render-kernels": "bench_render_kernels",
    "bench-spatial-map": "bench_spatial_map",
    "visual-quality": "visual_quality",
    "flicker-flow": "flicker_flow",
    "quick-quality-check": "quick_quality_check",
    "profile-baseline": "profile_baseline",
    "qualify-backends": "qualify_backends",
    "compare-profiles": "compare_profiles",
    "qualify-quality": "qualify_quality",
    "qualify-runtime": "qualify_runtime",
    "qualify-mapping": "qualify_mapping",
    "qualify-dynamic": "qualify_dynamic",
    "validate-local": "validate_local",
    "video-check": "video_check",
}
TRAINING = {"prepare-depth": "prep_depth_dataset", "train-refiner": "train_rv_fix"}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(prog="kineticworld", description=__doc__)
    p.add_argument("command", choices=COMMANDS)
    if not args or args[0] in ("-h", "--help"):
        p.print_help()
        for name, (_, desc) in COMMANDS.items():
            print(f"  {name:22} {desc}")
        return 0
    command = args.pop(0)
    if command not in COMMANDS:
        p.error(f"unknown command: {command}")
    module = COMMANDS[command][0]
    if command in ("evaluate", "train"):
        choices = EVALUATION if command == "evaluate" else TRAINING
        sub = argparse.ArgumentParser(prog=f"kineticworld {command}")
        sub.add_argument("tool", choices=choices)
        if not args or args[0] in ("-h", "--help"):
            sub.print_help()
            return 0
        tool = args.pop(0)
        if tool not in choices:
            sub.error(f"unknown tool: {tool}")
        module += "." + choices[tool]
    old = sys.argv
    try:
        sys.argv = [f"kineticworld {command}", *args]
        result = import_module("kineticworld." + module).main()
        return 0 if result is None else result
    finally:
        sys.argv = old


if __name__ == "__main__":
    raise SystemExit(main())
