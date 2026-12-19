#!/usr/bin/env python3
"""Audit the environment, read-only workbooks, and available spatial layers."""

import importlib
import importlib.metadata
import json
import math
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "artifacts" / "logs"
PACKAGES = {
    "pandas": "pandas",
    "numpy": "numpy",
    "scipy": "scipy",
    "statsmodels": "statsmodels",
    "scikit-learn": "sklearn",
    "xgboost": "xgboost",
    "shap": "shap",
    "geopandas": "geopandas",
    "shapely": "shapely",
    "pyproj": "pyproj",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "openpyxl": "openpyxl",
    "pyarrow": "pyarrow",
}
OPTIONAL_PACKAGES = {"xgboost", "shap", "geopandas"}
WORKBOOKS = {
    "dimensions": "Pepper_Farm_Random_Plant_Dimension.xlsx",
    "harvest": "PEPPER_FARM_HARVEST_01.xlsx",
}
PLOTS = {f"PLOT_{number:02d}" for number in range(1, 13)}
SEED = 42


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def environment_manifest():
    packages = {}
    for name, module in PACKAGES.items():
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            version = None
        try:
            importlib.import_module(module)
            error = None
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        packages[name] = {
            "version": version,
            "optional": name in OPTIONAL_PACKAGES,
            "error": error,
            "needs_installation_or_repair": error is not None,
        }
    return {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "python_at_least_3_10": sys.version_info >= (3, 10),
        "packages": packages,
        "seed": SEED,
    }


def numeric(value):
    if isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def audit_sheet(raw, cached, kind, is_plot):
    from openpyxl.utils import get_column_letter

    header_rows = 3 if kind == "dimensions" and is_plot else 1
    header_rows = min(header_rows, raw.max_row)
    headers = [
        {"row": number, "cells": [cell.value for cell in row]}
        for number, row in enumerate(raw.iter_rows(min_row=1, max_row=header_rows), start=1)
    ]
    result = {
        "name": raw.title,
        "rows": raw.max_row,
        "columns": raw.max_column,
        "raw_headers": headers,
        "column_names": headers[-1]["cells"] if headers else [],
        "sample_raw_data_rows": [
            {"row": row_number, "cells": [cell.value for cell in row]}
            for row_number, row in enumerate(
                raw.iter_rows(min_row=header_rows + 1, max_row=min(raw.max_row, header_rows + 5)),
                start=header_rows + 1,
            )
        ] if raw.max_row > header_rows else [],
        "data_start_row": header_rows + 1,
        "data_end_row": raw.max_row,
        "missing_values": [],
        "non_numeric": [],
        "excluded_footnotes": [],
        "numeric_audited": is_plot,
    }
    if is_plot:
        actual_norm = [
            str(v).strip().upper() if v is not None else None for v in (headers[-1]["cells"] if headers else [])
        ]
        if kind == "dimensions":
            expected = ["NO"] + ["RH", "PH", "VW", "HW"] * 3
            result["expected_header_matches"] = actual_norm == expected
            # Extract the 3 randomly sampled COL NO values from Row 2
            r2_cells = headers[1]["cells"] if len(headers) >= 2 else []
            sampled_col_nos = []
            for idx in (1, 5, 9):
                val = r2_cells[idx] if idx < len(r2_cells) else None
                m_col = re.fullmatch(r"COL\s*NO:\s*(\d+)\s*", str(val).strip(), flags=re.IGNORECASE) if val is not None else None
                if m_col:
                    sampled_col_nos.append(int(m_col.group(1)))
            result["sampled_col_nos"] = sampled_col_nos
        else:
            expected_col = ["COL NO", "PLANT COUNT", "FRUIT COUNT", "TOTAL WEIGHT"]
            expected_row = ["ROW NO", "PLANT COUNT", "FRUIT COUNT", "TOTAL WEIGHT"]
            result["expected_header_matches"] = actual_norm in (expected_col, expected_row)
            result["harvest_col_header"] = headers[-1]["cells"][0] if headers and headers[-1]["cells"] else None
            result["harvest_col_nos"] = []

    if raw.max_row <= header_rows:
        return result
    raw_rows = raw.iter_rows(min_row=header_rows + 1)
    cached_rows = cached.iter_rows(min_row=header_rows + 1)
    for row_number, (raw_row, cached_row) in enumerate(
        zip(raw_rows, cached_rows), start=header_rows + 1
    ):
        values = [cell.value for cell in raw_row]
        if (
            kind == "dimensions"
            and is_plot
            and values.count("All readings are in cm") == 1
            and sum(value is not None for value in values) == 1
        ):
            result["excluded_footnotes"].append({"row": row_number, "text": "All readings are in cm"})
            continue
        if kind == "harvest" and is_plot and values and values[0] is not None and numeric(values[0]):
            result["harvest_col_nos"].append(int(float(values[0])))
        for column, (cell, cached_cell) in enumerate(zip(raw_row, cached_row), start=1):
            coordinate = f"{get_column_letter(column)}{row_number}"
            value = cell.value
            if value is None:
                result["missing_values"].append(coordinate)
            elif is_plot:
                checked = cached_cell.value if cell.data_type == "f" else value
                if not numeric(checked):
                    result["non_numeric"].append(
                        {"cell": coordinate, "raw_value": value, "evaluated_value": checked}
                    )
    return result


def audit_workbook(path, kind):
    from openpyxl import load_workbook

    raw = load_workbook(path, read_only=True, data_only=False)
    try:
        cached = load_workbook(path, read_only=True, data_only=True)
        try:
            names = raw.sheetnames
            plot_names = [name for name in names if name.upper().startswith("PLOT_")]
            return {
                "file": path.name,
                "sheet_names": names,
                "plot_sheet_names": plot_names,
                "sheets": [
                    audit_sheet(raw[name], cached[name], kind, name in PLOTS)
                    for name in names
                ],
            }
        finally:
            cached.close()
    finally:
        raw.close()


def spatial_inventory():
    candidates = [
        ROOT / "data" / "tanzania_maps",
        ROOT / "tanzania_maps",
        ROOT.parent / "tanzania_maps",
    ]
    folders = [path for path in candidates if path.is_dir()]
    inventory = {
        "candidate_directories": [str(path) for path in candidates],
        "map_directory": str(folders[0]) if folders else None,
        "discovered_directories": [str(path) for path in folders],
        "site": {"longitude": 37.743257, "latitude": -6.779281, "crs": "EPSG:4326"},
        "layers": [],
        "errors": [],
    }
    files = sorted({
        path.resolve()
        for folder in folders
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in {".geojson", ".json", ".shp"}
    })
    try:
        import geopandas as gpd
        from shapely.geometry import Point
    except ImportError as exc:
        inventory["errors"].append(f"Spatial audit unavailable: {type(exc).__name__}: {exc}")
        inventory["layers"] = [{"path": str(path), "error": "GeoPandas unavailable"} for path in files]
        return inventory

    point = gpd.GeoDataFrame(
        geometry=[Point(37.743257, -6.779281)], crs="EPSG:4326"
    )
    for path in files:
        layer = {"path": str(path), "is_geojson": False, "site_matches": [], "error": None}
        inventory["layers"].append(layer)
        try:
            if path.suffix.lower() in {".json", ".geojson"}:
                try:
                    with path.open(encoding="utf-8") as source:
                        content = json.load(source)
                    layer["is_geojson"] = isinstance(content, dict) and content.get("type") in {
                        "FeatureCollection", "Feature"
                    }
                except (ValueError, UnicodeError) as exc:
                    layer["geojson_error"] = f"{type(exc).__name__}: {exc}"
            frame = gpd.read_file(path)
            geometry_name = frame.geometry.name
            attributes = [column for column in frame.columns if column != geometry_name]
            layer.update({
                "crs": str(frame.crs) if frame.crs is not None else None,
                "geometry_types": sorted(str(value) for value in frame.geometry.geom_type.dropna().unique()),
                "feature_count": len(frame),
                "bounding_box": [float(value) if math.isfinite(value) else None for value in frame.total_bounds],
                "attribute_columns": attributes,
                "attribute_samples": {
                    column: frame[column].dropna().head(5).tolist() for column in attributes
                },
                "invalid_geometry_count": int((frame.geometry.notna() & ~frame.geometry.is_valid).sum()),
            })
            polygon = frame.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
            valid_polygon = polygon & frame.geometry.is_valid & ~frame.geometry.is_empty
            layer["polygon_feature_count"] = int(polygon.sum())
            layer["valid_polygon_feature_count"] = int(valid_polygon.sum())
            if polygon.any() and frame.crs is None:
                layer["error"] = "Polygon layer has no CRS; site containment cannot be established"
            elif valid_polygon.any():
                polygons = frame.loc[valid_polygon].reset_index(drop=True)
                joined = gpd.sjoin(
                    point.to_crs(frame.crs),
                    polygons[[geometry_name]],
                    how="inner",
                    predicate="intersects",
                )
                layer["site_matches"] = [
                    {column: polygons.iloc[int(index)][column] for column in attributes}
                    for index in joined["index_right"]
                ]
            evidence = json.dumps(
                {"path": path.name, "samples": layer["attribute_samples"], "matches": layer["site_matches"]},
                default=str,
            ).lower()
            layer["tanzania_evidence"] = "tanzania" in evidence or "tza" in evidence
            layer["qualifies_for_gate"] = bool(
                layer["is_geojson"] and layer["tanzania_evidence"] and layer["site_matches"]
            )
        except Exception as exc:
            layer["error"] = f"{type(exc).__name__}: {exc}"
            layer["qualifies_for_gate"] = False
    return inventory


def report(manifest, gate, audits, inventory):
    lines = [
        "# Stage 00 environment and workbook audit",
        "",
        f"**Gate: {'PASS' if gate['passed'] else 'FAIL'}**",
        "",
        "## Checks",
        "",
    ]
    for name, check in gate["checks"].items():
        lines.append(f"- {'PASS' if check['passed'] else 'FAIL'} {name}: {check['detail']}")
    lines += [
        "",
        "## Environment",
        "",
        f"- Python: `{manifest['python_version']}`",
        f"- Executable: `{manifest['python_executable']}`",
        f"- Seed: {SEED}",
    ]
    for name, info in manifest["packages"].items():
        status = info["version"] or "not installed"
        if info["error"]:
            status += f"; NEEDS INSTALLATION OR REPAIR: {info['error']}"
        lines.append(f"- {name} ({'optional' if info['optional'] else 'required'}): {status}")
    lines += [
        "",
        "## Spatial inventory",
        "",
        f"- Map directories: `{json.dumps(inventory['discovered_directories'])}`",
        "- Site: longitude 37.743257, latitude -6.779281 (EPSG:4326).",
        "- Point-in-polygon matches use valid polygons and include boundary intersections.",
        "- Administrative names are reported only where supplied by a matching layer; "
        "missing administrative levels cannot be determined from the available maps.",
    ]
    for error in inventory["errors"]:
        lines.append(f"- ERROR: {error}")
    for layer in inventory["layers"]:
        lines.append(f"- `{layer['path']}`: CRS `{layer.get('crs')}`, "
                     f"features {layer.get('feature_count', 'unknown')}, "
                     f"types `{json.dumps(layer.get('geometry_types', []))}`, "
                     f"site attributes `{json.dumps(layer['site_matches'], ensure_ascii=False, default=str)}`"
                     f"{'; ERROR: ' + layer['error'] if layer['error'] else ''}")
    lines.append("- Full layer metadata and attribute samples: `geo_inventory.json`.")
    lines += [
        "",
        "## Workbook audit",
        "",
        "Sheet names are the plot identifiers. In both workbooks, the harvest `Col NO` column "
        "refers to the exact same physical column index as the `COL NO` labels in Row 2 of each "
        "plant-dimension tab; the only difference is that 3 columns per plot were randomly sampled "
        "for plant architectural dimensions, whereas all columns per plot were harvested.",
        "",
        "### Col NO linkage summary (3 randomly sampled dimension columns vs all harvested columns)",
        "",
        "| Plot ID | Sampled Dimension `COL NO` (Row 2) | Harvest `Col NO` Range | Harvested Columns | Sampling Share | Matched |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for pid, info in sorted(gate.get("col_no_linkage", {}).items()):
        d_str = ", ".join(f"{c:02d}" for c in info["dimension_sampled_col_nos"])
        r_lo, r_hi = info["harvest_col_range"]
        n_h = info["harvest_total_cols"]
        share = 100.0 * len(info["dimension_sampled_col_nos"]) / n_h if n_h else 0.0
        lines.append(f"| {pid} | {d_str} | {r_lo}–{r_hi} | {n_h} | {share:.1f}% | {'PASS' if info['matched'] else 'FAIL'} |")
    lines += [
        "",
        "Headers are JSON arrays in column order; `null` denotes an empty header cell.",
        "Missing values are blank cells in the rectangular data region, including unused "
        "plant positions; they are not classified as corruptions.",
        "Formula cells are checked using their cached Excel values. The standalone "
        "dimension units footnote is excluded; other data rows are audited.",
        "Non-plot sheets, if present, are inventoried but not assessed for numeric data.",
    ]
    for audit in audits.values():
        lines += ["", f"### {audit['file']}", "", f"Sheet names: `{json.dumps(audit['sheet_names'])}`"]
        for sheet in audit["sheets"]:
            lines += [
                "",
                f"#### {sheet['name']}",
                "",
                f"- Dimensions: {sheet['rows']} rows × {sheet['columns']} columns.",
                f"- Data region: rows {sheet['data_start_row']}–{sheet['data_end_row']}, "
                f"all {sheet['columns']} columns (excluding listed footnotes).",
            ]
            for header in sheet["raw_headers"]:
                lines.append(f"- Raw header row {header['row']}: `{json.dumps(header['cells'], ensure_ascii=False, default=str)}`")
            lines.append(f"- Sample raw data rows: `{json.dumps(sheet['sample_raw_data_rows'], ensure_ascii=False, default=str)}`")
            lines.append(f"- Excluded footnotes: `{json.dumps(sheet['excluded_footnotes'], ensure_ascii=False)}`")
            lines.append(f"- Missing cells ({len(sheet['missing_values'])}): `{json.dumps(sheet['missing_values'])}`")
            if sheet["numeric_audited"]:
                lines.append(f"- Non-numeric cells ({len(sheet['non_numeric'])}): `{json.dumps(sheet['non_numeric'], ensure_ascii=False, default=str)}`")
            else:
                lines.append("- Numeric data audit: not applicable (non-plot sheet).")
    return "\n".join(lines) + "\n"


def main():
    for directory in ("src", "artifacts/clean", "artifacts/models", "artifacts/tables", "artifacts/figures", "artifacts/logs"):
        (ROOT / directory).mkdir(parents=True, exist_ok=True)

    manifest = environment_manifest()
    write_json(LOGS / "env_manifest.json", manifest)
    checks = {}

    def check(name, passed, detail):
        checks[name] = {"passed": bool(passed), "detail": detail}

    check("python_version", manifest["python_at_least_3_10"], manifest["python_version"])
    missing_packages = [
        name for name, info in manifest["packages"].items()
        if info["error"] and not info["optional"]
    ]
    check("required_packages", not missing_packages, f"Unavailable or broken: {missing_packages}")
    paths = {kind: ROOT / "data" / filename for kind, filename in WORKBOOKS.items()}
    missing_files = [str(path) for path in paths.values() if not path.is_file()]
    check("workbook_files", not missing_files, f"Missing: {missing_files}")
    audits = {}
    errors = []
    if manifest["packages"]["openpyxl"]["error"] is None:
        for kind, path in paths.items():
            if path.is_file():
                try:
                    audits[kind] = audit_workbook(path, kind)
                except Exception as exc:
                    errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
    else:
        errors.append("openpyxl is unavailable; workbook audit could not run")
    check("workbooks_readable", len(audits) == len(WORKBOOKS) and not errors, f"Errors: {errors}")
    plot_details = {
        kind: {
            "missing": sorted(PLOTS - set(audit["plot_sheet_names"])),
            "unexpected": sorted(set(audit["plot_sheet_names"]) - PLOTS),
            "count": len(audit["plot_sheet_names"]),
        }
        for kind, audit in audits.items()
    }
    check(
        "matching_plot_sheets",
        len(audits) == len(WORKBOOKS)
        and all(set(audit["plot_sheet_names"]) == PLOTS and len(audit["plot_sheet_names"]) == 12 for audit in audits.values()),
        json.dumps(plot_details),
    )
    bad_headers = [
        f"{kind}/{sheet['name']}"
        for kind, audit in audits.items()
        for sheet in audit["sheets"]
        if sheet["numeric_audited"] and not sheet["expected_header_matches"]
    ]
    check("data_block_headers", len(audits) == len(WORKBOOKS) and not bad_headers, f"Unexpected headers: {bad_headers}")
    corruptions = [
        {"workbook": kind, "sheet": sheet["name"], **cell}
        for kind, audit in audits.items()
        for sheet in audit["sheets"]
        for cell in sheet["non_numeric"]
    ]
    check("numeric_data_blocks", len(audits) == len(WORKBOOKS) and not corruptions, f"Non-numeric cells ({len(corruptions)}): {json.dumps(corruptions, default=str)}")
    # Verify 1-to-1 Col NO linkage between dimension Row-2 COL NO (3 random/plot) and harvest Col NO (all/plot)
    col_linkage_summary = {}
    col_linkage_ok = len(audits) == len(WORKBOOKS)
    if col_linkage_ok:
        dim_sheets = {s["name"]: s for s in audits["dimensions"]["sheets"] if s["numeric_audited"]}
        harv_sheets = {s["name"]: s for s in audits["harvest"]["sheets"] if s["numeric_audited"]}
        total_sampled = 0
        total_harvested = 0
        for pid in sorted(PLOTS):
            d_cols = dim_sheets.get(pid, {}).get("sampled_col_nos", [])
            h_cols = harv_sheets.get(pid, {}).get("harvest_col_nos", [])
            missing_in_harv = sorted(set(d_cols) - set(h_cols))
            ok_plot = len(d_cols) == 3 and len(set(d_cols)) == 3 and len(missing_in_harv) == 0 and len(h_cols) >= 3
            col_linkage_ok = col_linkage_ok and ok_plot
            total_sampled += len(d_cols)
            total_harvested += len(h_cols)
            col_linkage_summary[pid] = {
                "dimension_sampled_col_nos": d_cols,
                "harvest_total_cols": len(h_cols),
                "harvest_col_range": [min(h_cols), max(h_cols)] if h_cols else [],
                "missing_in_harvest": missing_in_harv,
                "matched": ok_plot,
            }
        col_linkage_detail = (
            f"{total_sampled}/{total_harvested} sampled Col NOs matched 1-to-1 across 12 plots "
            f"(3 randomly sampled columns per plot vs all harvested columns)"
        )
    else:
        col_linkage_detail = "Workbooks could not be compared"
    check("col_no_linkage_verified", col_linkage_ok, col_linkage_detail)

    inventory = spatial_inventory()
    write_json(LOGS / "geo_inventory.json", inventory)
    qualifying_layers = [
        layer["path"] for layer in inventory["layers"] if layer.get("qualifies_for_gate")
    ]
    check(
        "tanzania_geojson_covers_site",
        bool(qualifying_layers),
        f"Qualifying layers: {qualifying_layers}; inventory errors: {inventory['errors']}",
    )
    gate = {
        "stage": "00",
        "passed": all(item["passed"] for item in checks.values()),
        "checks": checks,
        "col_no_linkage": col_linkage_summary,
    }
    write_json(LOGS / "00_gate.json", gate)
    (LOGS / "00_audit_report.md").write_text(report(manifest, gate, audits, inventory), encoding="utf-8")
    print(f"Stage 00 gate: {'PASS' if gate['passed'] else 'FAIL'}")
    for name, item in checks.items():
        print(f"  {'PASS' if item['passed'] else 'FAIL'} {name}: {item['detail']}")
    return 0 if gate["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
