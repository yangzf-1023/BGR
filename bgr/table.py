"""Aggregate scene metrics and render the paper's main table."""

from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean

MAIN_DATASETS = ("DTU-15", "7-Scenes", "Replica")
MAIN_MODELS = ("omega", "da3", "pi3x", "vggt_d")
METRICS = ("spearman", "kendall", "ause", "aurc_mm")
SCENE_COUNTS = {"DTU-15": 15, "7-Scenes": 7, "Replica": 8}
SETTINGS = {"DTU-15": "canonical", "7-Scenes": "canonical", "Replica": "canonical"}
DATASET_LABELS = {"DTU-15": "DTU", "7-Scenes": "7-Scenes", "Replica": "Replica"}
MODEL_LABELS = {
    "omega": r"VGGT-$\Omega$",
    "da3": "Depth Anything~3",
    "pi3x": "Pi3X",
    "vggt_d": "VGGT",
}
PER_SCENE_FIELDS = (
    "dataset", "model", "scene", "source",
    "native_spearman", "native_kendall", "native_ause", "native_aurc_mm",
    "bgr_spearman", "bgr_kendall", "bgr_ause", "bgr_aurc_mm",
)
CELL_FIELDS = ["dataset", "setting", "model", "scene_count"]
for _metric in METRICS:
    CELL_FIELDS.extend([f"native_{_metric}", f"bgr_{_metric}", f"gain_{_metric}"])


def _scene_sort_key(dataset: str, scene: str):
    if dataset == "DTU-15":
        value = scene[4:] if scene.startswith("scan") else scene
        return (int(value),)
    return (scene,)


def load_main_per_scene(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row.get("dataset") in MAIN_DATASETS and row.get("model") in MAIN_MODELS
        ]
    if not rows:
        raise ValueError(f"no main-table rows found in {path}")
    for row in rows:
        for key in PER_SCENE_FIELDS:
            if key not in row:
                raise ValueError(f"missing column {key!r} in {path}")
            if key not in {"dataset", "model", "scene", "source"}:
                value = float(row[key])
                if not math.isfinite(value):
                    raise ValueError(f"non-finite value in {path}: {row}")
    rows.sort(
        key=lambda row: (
            MAIN_DATASETS.index(row["dataset"]),
            MAIN_MODELS.index(row["model"]),
            _scene_sort_key(row["dataset"], row["scene"]),
        )
    )
    keys = [(r["dataset"], r["model"], r["scene"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate dataset/model/scene row")
    return rows


def aggregate_rows(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        dataset, model = row["dataset"], row["model"]
        if dataset in MAIN_DATASETS and model in MAIN_MODELS:
            grouped[(dataset, model)].append(row)
    expected = {(d, m) for d in MAIN_DATASETS for m in MAIN_MODELS}
    if set(grouped) != expected:
        raise ValueError(f"incomplete model/dataset cells: missing {sorted(expected - set(grouped))}")
    output: list[dict[str, object]] = []
    for dataset in MAIN_DATASETS:
        for model in MAIN_MODELS:
            items = grouped[(dataset, model)]
            if len(items) != SCENE_COUNTS[dataset]:
                raise ValueError(f"{dataset}/{model}: expected {SCENE_COUNTS[dataset]} scenes, got {len(items)}")
            cell: dict[str, object] = {
                "dataset": dataset,
                "setting": SETTINGS[dataset],
                "model": model,
                "scene_count": len(items),
            }
            for metric in METRICS:
                native = fmean(float(x[f"native_{metric}"]) for x in items)
                bgr = fmean(float(x[f"bgr_{metric}"]) for x in items)
                cell[f"native_{metric}"] = native
                cell[f"bgr_{metric}"] = bgr
                cell[f"gain_{metric}"] = native - bgr
            output.append(cell)
    return output


def read_cell_means(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row.get("dataset") in MAIN_DATASETS and row.get("model") in MAIN_MODELS
        ]
    for row in rows:
        for key in CELL_FIELDS:
            if key not in row:
                raise ValueError(f"missing column {key!r} in {path}")
    rows.sort(key=lambda row: (MAIN_DATASETS.index(row["dataset"]), MAIN_MODELS.index(row["model"])))
    return rows


def verify_cell_means(rows: list[dict[str, str]], recorded: list[dict[str, str]], tol: float = 1e-12) -> dict:
    expected = aggregate_rows(rows)
    recorded_by_key = {(r["dataset"], r["model"]): r for r in recorded}
    expected_keys = {(r["dataset"], r["model"]) for r in expected}
    if set(recorded_by_key) != expected_keys or len(recorded) != len(expected):
        raise ValueError("cell_means keys do not match per_scene cells")
    max_error = 0.0
    checks = 0
    for cell in expected:
        got = recorded_by_key[(cell["dataset"], cell["model"])]
        if int(got["scene_count"]) != int(cell["scene_count"]) or got["setting"] != cell["setting"]:
            raise ValueError(f"metadata mismatch for {cell['dataset']}/{cell['model']}")
        for key in CELL_FIELDS[3:]:
            error = abs(float(cell[key]) - float(got[key]))
            max_error = max(max_error, error)
            checks += 1
            if error > tol:
                raise ValueError(f"cell mean mismatch {cell['dataset']}/{cell['model']}/{key}: {cell[key]} != {got[key]}")
    return {"checks": checks, "max_abs_error": max_error}


def format_main_table(cell_means: list[dict[str, object]]) -> str:
    by_key = {(str(r["dataset"]), str(r["model"])): r for r in cell_means}
    lines = [
        r"\begin{table*}[!tb]",
        r"\centering",
        r"\small",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrrrr@{}}",
        r"\toprule",
        r"Dataset & Model & \multicolumn{2}{c}{Spearman $\downarrow$} &",
        r"\multicolumn{2}{c}{Kendall $\downarrow$} &",
        r"\multicolumn{2}{c}{AUSE $\downarrow$} &",
        r"\multicolumn{2}{c}{AURC $\downarrow$} \\",
        r"& & \nativescore{} & \bgrscore{} & \nativescore{} & \bgrscore{} & \nativescore{} & \bgrscore{} & \nativescore{} & \bgrscore{} \\",
        r"\midrule",
    ]
    for dataset_idx, dataset in enumerate(MAIN_DATASETS):
        for model_idx, model in enumerate(MAIN_MODELS):
            row = by_key[(dataset, model)]
            values = []
            for metric in METRICS:
                native = float(row[f"native_{metric}"])
                bgr = float(row[f"bgr_{metric}"])
                native_text, bgr_text = f"{native:.4f}", f"{bgr:.4f}"
                if native < bgr:
                    native_text = rf"\textbf{{{native_text}}}"
                elif bgr < native:
                    bgr_text = rf"\textbf{{{bgr_text}}}"
                values.extend([native_text, bgr_text])
            dataset_label = DATASET_LABELS[dataset] if model_idx == 0 else ""
            prefix = f"{dataset_label} & " if dataset_label else "& "
            lines.append(prefix + " & ".join([MODEL_LABELS[model], *values]) + r" \\")
        if dataset_idx != len(MAIN_DATASETS) - 1:
            lines.append(r"\midrule")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}",
        r"\caption{Primary static results. Means of point reliability metrics,",
        r"with equal weight assigned to each scene. One unchanged \bgrscore{} rule improves every",
        r"reported combination of model, dataset, and metric. Bold marks the better",
        r"score. Depth Anything~3 denotes the LARGE-1.1 Any-view variant, and VGGT uses its depth head. Lower values are better, and AURC is in mm.}",
        r"\label{tab:main}",
        r"\end{table*}",
    ])
    return "\n".join(lines) + "\n"


def extract_table_block(text: str, label: str = "tab:main") -> str:
    marker = f"\\label{{{label}}}"
    pos = text.find(marker)
    if pos < 0:
        raise ValueError(f"label {label!r} not found")
    start = text.rfind("\\begin{table", 0, pos)
    end = text.find("\\end{table*}", pos)
    if start < 0 or end < 0:
        raise ValueError(f"could not extract table block for {label!r}")
    return text[start : end + len("\\end{table*}")]


def _numeric_values(text: str) -> list[float]:
    lines = [
        line for line in text.splitlines()
        if line.rstrip().endswith(r"\\")
        and " & " in line
        and not line.strip().startswith(("Dataset &", "& &"))
    ]
    cleaned = "\n".join(lines).replace(r"\textbf{", "").replace("}", "")
    return [float(x) for x in re.findall(r"(?<![A-Za-z0-9])-?(?:\.\d+|\d+\.\d+)", cleaned)]


def verify_table_text(generated: str, reference_text: str, label: str = "tab:main") -> dict:
    reference = extract_table_block(reference_text, label)
    if generated.rstrip("\n") != reference.rstrip("\n"):
        for index, (a, b) in enumerate(zip(generated.splitlines(), reference.splitlines())):
            if a != b:
                raise ValueError(f"table mismatch at line {index + 1}:\n generated={a!r}\n reference={b!r}")
        raise ValueError("table mismatch in line count or trailing content")
    values = _numeric_values(generated)
    if len(values) != 96:
        raise ValueError(f"expected 96 main-table values, got {len(values)}")
    return {"exact_match": True, "table_values": len(values)}


def collect_scene_metrics(metrics_root: str | Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(Path(metrics_root).rglob("metrics.json")):
        try:
            payload = json.loads(path.read_text())
        except Exception:
            continue
        if payload.get("contract_version") != "bgr_main_scene_v1":
            continue
        dataset, model = payload.get("dataset"), payload.get("model")
        if dataset not in MAIN_DATASETS or model not in MAIN_MODELS:
            continue
        metrics = payload["metrics"]
        rows.append({
            "dataset": str(dataset),
            "model": str(model),
            "scene": str(payload["scene"]),
            "source": str(path),
            **{f"native_{q}": repr(float(metrics["native"][q])) for q in METRICS},
            **{f"bgr_{q}": repr(float(metrics["bgr"][q])) for q in METRICS},
        })
    if not rows:
        raise ValueError(f"no bgr_main_scene_v1 metrics.json files under {metrics_root}")
    rows.sort(
        key=lambda row: (
            MAIN_DATASETS.index(row["dataset"]),
            MAIN_MODELS.index(row["model"]),
            _scene_sort_key(row["dataset"], row["scene"]),
        )
    )
    return rows


def _write_csv(path: str | Path, fieldnames: tuple[str, ...] | list[str], rows: list[dict[str, object]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def build_table(
    output: str | Path,
    per_scene: str | Path | None = None,
    cell_means: str | Path | None = None,
    metrics_root: str | Path | None = None,
    reference_tex: str | Path | None = None,
    per_scene_output: str | Path | None = None,
    means_output: str | Path | None = None,
    summary_json: str | Path | None = None,
) -> dict:
    if metrics_root is not None:
        rows = collect_scene_metrics(metrics_root)
        means = aggregate_rows(rows)
        if per_scene_output is not None:
            _write_csv(per_scene_output, PER_SCENE_FIELDS, rows)
    else:
        if per_scene is None:
            raise ValueError("one of per_scene or metrics_root is required")
        rows = load_main_per_scene(per_scene)
        means = aggregate_rows(rows)
        if cell_means is not None:
            recorded = read_cell_means(cell_means)
            verify_cell_means(rows, recorded)
    if means_output is not None:
        _write_csv(means_output, CELL_FIELDS, means)
    table_text = format_main_table(means)
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(table_text)
    summary = {
        "status": "pass",
        "datasets": list(MAIN_DATASETS),
        "models": list(MAIN_MODELS),
        "scene_rows": len(rows),
        "mean_rows": len(means),
        "table_values": 96,
        "output": _display_path(output_path),
    }
    if reference_tex is not None:
        summary.update(verify_table_text(table_text, Path(reference_tex).read_text()))
    if summary_json is not None:
        summary_path = Path(summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary
