from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import format_path, load_config, resolve_root


def _path(root: Path, value: str | Path | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else root / path


def _scene_value(dataset: str, scene: str | int) -> str | int:
    if dataset != "DTU-15":
        return str(scene)
    text = str(scene)
    return int(text[4:]) if text.startswith("scan") else int(text)


def _scene_label(dataset: str, scene: str | int) -> str:
    value = _scene_value(dataset, scene)
    return f"scan{value}" if dataset == "DTU-15" else str(value)


def _dataset_scenes(config: dict, dataset: str) -> list[str | int]:
    return list(config["datasets"][dataset]["scenes"])


def _repo_for_model(config: dict, model: str, root: Path) -> Path | None:
    key = {"omega": "omega", "da3": "da3", "pi3x": "pi3", "vggt_d": "vggt"}.get(model)
    value = config.get("third_party", {}).get(key)
    return _path(root, value)


def _run_forward(config: dict, root: Path, dataset: str, model: str, scene: str | int,
                 output: Path, device: str, checkpoint: str | None = None,
                 repo: str | None = None, image_dir: str | None = None) -> dict:
    from .forward import run_forward

    ds = config["datasets"][dataset]
    scene = _scene_value(dataset, scene)
    if image_dir is not None:
        images = _path(root, image_dir)
    elif dataset == "DTU-15":
        images = format_path(ds["image_dir"], root, scene)
    else:
        from .datasets import stage_manifest_views

        manifest = _path(root, ds["manifest"])
        images = output.parent / "staged_inputs"
        stage_manifest_views(manifest, str(scene), images, root)
    ckpt = _path(root, checkpoint) if checkpoint is not None else _path(root, config["models"][model]["checkpoint"])
    model_repo = _path(root, repo) if repo is not None else _repo_for_model(config, model, root)
    spec = config["models"][model]
    kwargs = {}
    if model == "da3":
        kwargs["process_res"] = int(spec.get("process_res", 504))
    elif model == "pi3x":
        kwargs["pixel_limit"] = int(spec.get("pixel_limit", 255000))
    return run_forward(model, images, ckpt, output, device=device, repo=model_repo, **kwargs)


def _run_align(config: dict, root: Path, dataset: str, scene: str | int,
               forward_npz: Path, output_json: Path) -> dict:
    from .align import align_dtu_scene, align_mesh_scene, estimate_dtu_camera_transform

    ds = config["datasets"][dataset]
    params = ds["alignment"]
    scene = _scene_value(dataset, scene)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    if dataset == "DTU-15":
        calib_dir = format_path(ds["calibration_dir"], root, scene)
        init_json = output_json.parent / "camera_center_init.transform.json"
        estimate_dtu_camera_transform(forward_npz, calib_dir, init_json)
        return align_dtu_scene(
            forward_npz,
            format_path(ds["gt_points"], root, scene),
            init_json,
            format_path(ds["obs_mask"], root, scene),
            format_path(ds["plane"], root, scene),
            output_json,
            voxel_size=float(params["voxel"]),
            max_icp_points=int(params.get("max_points", 200000)),
            iterations=int(params.get("iterations", 30)),
            trim_fraction=float(params.get("trim_fraction", 0.9)),
            max_correspondence=float(params.get("max_correspondence", 20.0)),
            with_scale=bool(params.get("with_scale", False)),
        )
    from .datasets import manifest_rows

    manifest = _path(root, ds["manifest"])
    rows = manifest_rows(manifest, str(scene), root)
    if rows[0].get("gt_mesh_path"):
        gt_mesh = Path(rows[0]["gt_mesh_path"])
    else:
        gt_mesh = format_path(ds["gt_mesh_template"], root, scene)
    return align_mesh_scene(
        forward_npz,
        manifest,
        str(scene),
        gt_mesh,
        output_json,
        root,
        voxel_m=float(params["voxel"]),
        max_points=int(params.get("max_points", 200000)),
        iterations=int(params.get("iterations", 30)),
        trim_fraction=float(params.get("trim_fraction", 0.9)),
        max_correspondence_m=float(params.get("max_correspondence", 0.05)),
        gt_sample_count=int(params.get("gt_sample_count", 1000000)),
    )


def _run_evaluate(config: dict, root: Path, dataset: str, model: str, scene: str | int,
                  forward_npz: Path, geometry_npz: Path, transform_json: Path,
                  output_json: Path, uncertainty: Path | None = None) -> dict:
    from .evaluate import evaluate_dtu_scene, evaluate_mesh_scene

    ds = config["datasets"][dataset]
    scene = _scene_value(dataset, scene)
    sample_max = int(ds.get("evaluation", {}).get("sample_max", 200000))
    if dataset == "DTU-15":
        return evaluate_dtu_scene(
            forward_npz,
            geometry_npz,
            transform_json,
            format_path(ds["obs_mask"], root, scene),
            format_path(ds["gt_points"], root, scene),
            int(scene),
            model,
            output_json,
            sample_max=sample_max,
            uncertainty_npz=uncertainty,
        )
    manifest = _path(root, ds["manifest"])
    from .datasets import manifest_rows

    rows = manifest_rows(manifest, str(scene), root)
    if rows[0].get("gt_mesh_path"):
        gt_mesh = Path(rows[0]["gt_mesh_path"])
    elif ds.get("gt_mesh_template"):
        gt_mesh = format_path(ds["gt_mesh_template"], root, scene)
    else:
        gt_mesh = None
    return evaluate_mesh_scene(
        dataset,
        forward_npz,
        geometry_npz,
        transform_json,
        manifest,
        str(scene),
        model,
        output_json,
        root,
        gt_mesh_path=gt_mesh,
        sample_max=sample_max,
        uncertainty_npz=uncertainty,
    )


def _run_scene(config: dict, root: Path, dataset: str, model: str, scene: str | int,
               out_root: Path, stages: set[str], device: str, overwrite: bool,
               checkpoint: str | None = None, repo: str | None = None,
               image_dir: str | None = None) -> dict:
    from .geometry import compute_dense_geometry

    scene = _scene_value(dataset, scene)
    scene_name = _scene_label(dataset, scene)
    scene_dir = out_root / dataset / model / scene_name
    forward_npz = scene_dir / "forward" / "prediction.npz"
    geometry_npz = scene_dir / "dense_geometry" / "dense_geometry.npz"
    transform_json = scene_dir / "alignment" / "unfiltered.transform.json"
    metrics_json = scene_dir / "metrics.json"
    steps: dict[str, str] = {}
    if "forward" in stages:
        if forward_npz.exists() and not overwrite:
            steps["forward"] = "reused"
        else:
            _run_forward(config, root, dataset, model, scene, forward_npz, device, checkpoint, repo, image_dir)
            steps["forward"] = "complete"
    if "geometry" in stages:
        if geometry_npz.exists() and not overwrite:
            steps["geometry"] = "reused"
        else:
            if not forward_npz.exists():
                raise FileNotFoundError(f"forward missing for geometry: {forward_npz}")
            compute_dense_geometry(forward_npz, geometry_npz, device=device)
            steps["geometry"] = "complete"
    if "align" in stages:
        if transform_json.exists() and not overwrite:
            steps["align"] = "reused"
        else:
            if not forward_npz.exists():
                raise FileNotFoundError(f"forward missing for alignment: {forward_npz}")
            _run_align(config, root, dataset, scene, forward_npz, transform_json)
            steps["align"] = "complete"
    if "evaluate" in stages:
        if metrics_json.exists() and not overwrite:
            steps["evaluate"] = "reused"
        else:
            if not geometry_npz.exists() or not transform_json.exists():
                raise FileNotFoundError("geometry or alignment missing for evaluation")
            _run_evaluate(config, root, dataset, model, scene, forward_npz, geometry_npz, transform_json, metrics_json)
            steps["evaluate"] = "complete"
    return {"dataset": dataset, "model": model, "scene": scene_name, **steps}


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=None)
    parser.add_argument("--root", default=None)


def _parse_stages(value: str) -> set[str]:
    if value == "all":
        return {"forward", "geometry", "align", "evaluate"}
    names = {x.strip() for x in value.split(",") if x.strip()}
    allowed = {"forward", "geometry", "align", "evaluate"}
    if not names <= allowed:
        raise ValueError(f"invalid stages {sorted(names - allowed)}")
    return names


def cmd_table(args) -> dict:
    from .table import build_table

    config = load_config(args.config)
    root = resolve_root(config, args.root)
    per_scene = _path(root, args.per_scene)
    cell_means = _path(root, args.cell_means)
    metrics_root = _path(root, args.metrics_root)
    output = _path(root, args.output or "outputs/main_table.tex")
    reference = _path(root, args.reference_tex)
    if per_scene is None and metrics_root is None:
        raise SystemExit("pass --per-scene or --metrics-root")
    summary = build_table(
        output,
        per_scene=per_scene,
        cell_means=cell_means,
        metrics_root=metrics_root,
        reference_tex=reference,
        per_scene_output=_path(root, args.per_scene_output),
        means_output=_path(root, args.means_output),
        summary_json=_path(root, args.summary_json),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def cmd_stage(args) -> dict:
    from .datasets import stage_manifest_views

    config = load_config(args.config)
    root = resolve_root(config, args.root)
    manifest = _path(root, config["datasets"][args.dataset]["manifest"])
    output = _path(root, args.output)
    stage_manifest_views(manifest, str(args.scene), output, root)
    summary = {"dataset": args.dataset, "scene": args.scene, "output": str(output), "status": "complete"}
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def cmd_prepare_manifests(args) -> dict:
    from .manifests import prepare_7scenes_manifest, prepare_replica_manifest

    config = load_config(args.config)
    root = resolve_root(config, args.root)
    results = {}
    if args.dataset in ("7-Scenes", "all"):
        raw_root = _path(root, args.raw_root) if args.raw_root else root / "data/raw/external_generalization/7scenes/7Scenes"
        output = _path(root, config["datasets"]["7-Scenes"]["manifest"])
        results["7-Scenes"] = prepare_7scenes_manifest(raw_root, output, root)
    if args.dataset in ("Replica", "all"):
        raw_root = _path(root, args.raw_root) if args.raw_root else root / "data/raw/external_generalization/replica/Replica"
        gt_root = _path(root, args.gt_root) if args.gt_root else root / "data/raw/external_generalization/replica_gt/cull_replica_mesh"
        processed = _path(root, args.processed_root) if args.processed_root else root / "data/processed/aaai_external_transfer/replica_v1"
        output = _path(root, config["datasets"]["Replica"]["manifest"])
        results["Replica"] = prepare_replica_manifest(raw_root, gt_root, processed, output, root)
    print(json.dumps(results, indent=2, sort_keys=True))
    return results


def cmd_forward(args) -> dict:
    config = load_config(args.config)
    root = resolve_root(config, args.root)
    out_root = _path(root, config.get("output_root", "outputs/main"))
    scene_name = _scene_label(args.dataset, args.scene)
    output = _path(root, args.output) or (out_root / args.dataset / args.model / scene_name / "forward" / "prediction.npz")
    meta = _run_forward(
        config, root, args.dataset, args.model, args.scene, output,
        args.device, args.checkpoint, args.repo, args.image_dir,
    )
    print(json.dumps(meta, indent=2, sort_keys=True))
    return meta


def cmd_geometry(args) -> dict:
    from .geometry import compute_dense_geometry

    config = load_config(args.config)
    root = resolve_root(config, args.root)
    meta = compute_dense_geometry(
        _path(root, args.forward),
        _path(root, args.output),
        device=args.device,
        chunk_size=args.chunk_size,
    )
    print(json.dumps(meta, indent=2, sort_keys=True))
    return meta


def cmd_align(args) -> dict:
    config = load_config(args.config)
    root = resolve_root(config, args.root)
    out_root = _path(root, config.get("output_root", "outputs/main"))
    scene_name = _scene_label(args.dataset, args.scene)
    if args.forward is None:
        if args.model is None:
            raise SystemExit("--forward or --model is required")
        forward = out_root / args.dataset / args.model / scene_name / "forward" / "prediction.npz"
    else:
        forward = _path(root, args.forward)
    if args.output is None:
        if args.model is None:
            raise SystemExit("--output or --model is required")
        output = out_root / args.dataset / args.model / scene_name / "alignment" / "unfiltered.transform.json"
    else:
        output = _path(root, args.output)
    payload = _run_align(config, root, args.dataset, args.scene, forward, output)
    print(json.dumps({"output": str(output), "transform": payload["transform"]}, indent=2, sort_keys=True))
    return payload


def cmd_evaluate(args) -> dict:
    config = load_config(args.config)
    root = resolve_root(config, args.root)
    out_root = _path(root, config.get("output_root", "outputs/main"))
    scene_name = _scene_label(args.dataset, args.scene)
    scene_dir = out_root / args.dataset / args.model / scene_name
    forward = _path(root, args.forward) if args.forward else scene_dir / "forward" / "prediction.npz"
    geometry = _path(root, args.geometry) if args.geometry else scene_dir / "dense_geometry" / "dense_geometry.npz"
    transform = _path(root, args.transform) or scene_dir / "alignment" / "unfiltered.transform.json"
    output = _path(root, args.output) or scene_dir / "metrics.json"
    uncertainty = _path(root, args.uncertainty)
    payload = _run_evaluate(config, root, args.dataset, args.model, args.scene, forward, geometry, transform, output, uncertainty)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def cmd_run_scene(args) -> dict:
    config = load_config(args.config)
    root = resolve_root(config, args.root)
    out_root = _path(root, args.out_root) if args.out_root else _path(root, config.get("output_root", "outputs/main"))
    summary = _run_scene(
        config, root, args.dataset, args.model, args.scene, out_root,
        _parse_stages(args.stages), args.device, args.overwrite, args.checkpoint, args.repo, args.image_dir,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def cmd_run_benchmark(args) -> dict:
    config = load_config(args.config)
    root = resolve_root(config, args.root)
    out_root = _path(root, args.out_root) if args.out_root else _path(root, config.get("output_root", "outputs/main"))
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    models = [x.strip() for x in args.models.split(",") if x.strip()]
    stages = _parse_stages(args.stages)
    results, failures = [], []
    for dataset in datasets:
        scenes = [x.strip() for x in args.scenes.split(",")] if args.scenes else _dataset_scenes(config, dataset)
        for model in models:
            for scene in scenes:
                scene_value = _scene_value(dataset, scene)
                try:
                    result = _run_scene(
                        config, root, dataset, model, scene_value, out_root,
                        stages, args.device, args.overwrite, args.checkpoint, args.repo, args.image_dir,
                    )
                    results.append(result)
                    print(json.dumps(result, sort_keys=True), flush=True)
                except Exception as exc:
                    failure = {"dataset": dataset, "model": model, "scene": str(scene), "error": f"{type(exc).__name__}: {exc}"}
                    failures.append(failure)
                    print(json.dumps(failure, sort_keys=True), flush=True)
    summary = {"status": "pass" if not failures else "failed", "completed": len(results), "failed": failures, "results": results}
    print(json.dumps({"status": summary["status"], "completed": summary["completed"], "failed": len(failures)}, indent=2))
    if failures:
        raise SystemExit(1)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bgr", description="Minimal BGR main-table reproduction.")
    sub = parser.add_subparsers(dest="command", required=True)

    table = sub.add_parser("table", help="Aggregate scene metrics and render the main LaTeX table.")
    _common(table)
    table.add_argument("--per-scene", default=None)
    table.add_argument("--cell-means", default=None)
    table.add_argument("--metrics-root", default=None)
    table.add_argument("--output", default=None)
    table.add_argument("--reference-tex", default=None)
    table.add_argument("--per-scene-output", default=None)
    table.add_argument("--means-output", default=None)
    table.add_argument("--summary-json", default=None)
    table.set_defaults(func=cmd_table)

    stage = sub.add_parser("stage", help="Stage manifest-selected RGB views as ordered links.")
    _common(stage)
    stage.add_argument("--dataset", required=True, choices=("7-Scenes", "Replica"))
    stage.add_argument("--scene", required=True)
    stage.add_argument("--output", required=True)
    stage.set_defaults(func=cmd_stage)

    manifests = sub.add_parser("prepare-manifests", help="Generate deterministic 49-view manifests from raw datasets.")
    _common(manifests)
    manifests.add_argument("--dataset", choices=("7-Scenes", "Replica", "all"), default="all")
    manifests.add_argument("--raw-root", default=None)
    manifests.add_argument("--gt-root", default=None)
    manifests.add_argument("--processed-root", default=None)
    manifests.set_defaults(func=cmd_prepare_manifests)

    forward = sub.add_parser("forward", help="Run one frozen RGB-only model forward.")
    _common(forward)
    forward.add_argument("--dataset", required=True, choices=("DTU-15", "7-Scenes", "Replica"))
    forward.add_argument("--model", required=True, choices=("omega", "da3", "pi3x", "vggt_d"))
    forward.add_argument("--scene", required=True)
    forward.add_argument("--output", default=None)
    forward.add_argument("--device", default="auto")
    forward.add_argument("--checkpoint", default=None)
    forward.add_argument("--repo", default=None)
    forward.add_argument("--image-dir", default=None)
    forward.set_defaults(func=cmd_forward)

    geometry = sub.add_parser("geometry", help="Compute dense cross-view depth residuals.")
    _common(geometry)
    geometry.add_argument("--forward", required=True)
    geometry.add_argument("--output", required=True)
    geometry.add_argument("--device", default="auto")
    geometry.add_argument("--chunk-size", type=int, default=32768)
    geometry.set_defaults(func=cmd_geometry)

    align = sub.add_parser("align", help="Estimate the frozen evaluation-only alignment.")
    _common(align)
    align.add_argument("--dataset", required=True, choices=("DTU-15", "7-Scenes", "Replica"))
    align.add_argument("--scene", required=True)
    align.add_argument("--model", choices=("omega", "da3", "pi3x", "vggt_d"), default=None)
    align.add_argument("--forward", default=None)
    align.add_argument("--output", default=None)
    align.set_defaults(func=cmd_align)

    evaluate = sub.add_parser("evaluate", help="Compute one scene's Native and BGR metrics.")
    _common(evaluate)
    evaluate.add_argument("--dataset", required=True, choices=("DTU-15", "7-Scenes", "Replica"))
    evaluate.add_argument("--model", required=True, choices=("omega", "da3", "pi3x", "vggt_d"))
    evaluate.add_argument("--scene", required=True)
    evaluate.add_argument("--forward", default=None)
    evaluate.add_argument("--geometry", default=None)
    evaluate.add_argument("--uncertainty", default=None)
    evaluate.add_argument("--transform", default=None)
    evaluate.add_argument("--output", default=None)
    evaluate.set_defaults(func=cmd_evaluate)

    run_scene = sub.add_parser("run-scene", help="Run or resume all steps for one dataset/model/scene.")
    _common(run_scene)
    run_scene.add_argument("--dataset", required=True, choices=("DTU-15", "7-Scenes", "Replica"))
    run_scene.add_argument("--model", required=True, choices=("omega", "da3", "pi3x", "vggt_d"))
    run_scene.add_argument("--scene", required=True)
    run_scene.add_argument("--out-root", default=None)
    run_scene.add_argument("--stages", default="all")
    run_scene.add_argument("--device", default="auto")
    run_scene.add_argument("--checkpoint", default=None)
    run_scene.add_argument("--repo", default=None)
    run_scene.add_argument("--image-dir", default=None)
    run_scene.add_argument("--overwrite", action="store_true")
    run_scene.set_defaults(func=cmd_run_scene)

    benchmark = sub.add_parser("run-benchmark", help="Run all main-table scenes for selected models/datasets.")
    _common(benchmark)
    benchmark.add_argument("--datasets", default="DTU-15,7-Scenes,Replica")
    benchmark.add_argument("--models", default="omega,da3,pi3x,vggt_d")
    benchmark.add_argument("--scenes", default=None)
    benchmark.add_argument("--out-root", default=None)
    benchmark.add_argument("--stages", default="all")
    benchmark.add_argument("--device", default="auto")
    benchmark.add_argument("--checkpoint", default=None)
    benchmark.add_argument("--repo", default=None)
    benchmark.add_argument("--image-dir", default=None)
    benchmark.add_argument("--overwrite", action="store_true")
    benchmark.set_defaults(func=cmd_run_benchmark)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0
