from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.checkpoint_solver import (
    export_checkpoint_result,
    load_height_lines,
    solve_checkpoint_trajectory,
)
from src.dem_loader import generate_demo_dem, load_dem
from src.geospatial import GeographicDemGeoref, WebMercatorDemGeoref
from src.geotiff_loader import inspect_geotiff_metadata
from src.nmea_parser import load_nmea_file
from src.relief_profile import build_observed_profile
from src.report import export_analysis
from src.telemetry_loader import generate_demo_telemetry
from src.terrain_dem_builder import prepare_dem_from_geotiff
from src.terrain_correlator import correlate_profile, route_result_from_points
from src.utils import load_config
from src.validation import (
    format_validation_table,
    run_cross_flat_confidence_test,
    run_localization_validation,
)


def run_smoke_test() -> None:
    root = Path(__file__).resolve().parent
    config = load_config(root / "config.json")
    dem = generate_demo_dem(config)
    telemetry, _ = generate_demo_telemetry(dem, config)
    observed = build_observed_profile(
        telemetry,
        absolute_altitude_m=float(config["absolute_altitude_m"]),
    )
    timestamps = np.asarray([record.timestamp_s for record in telemetry], dtype=float)
    result = correlate_profile(dem, observed, config, timestamps_s=timestamps)
    print(
        "OK "
        f"score={result.score:.3f} "
        f"azimuth={result.azimuth_deg:.0f} "
        f"speed={result.speed_mps * 3.6:.1f}km/h "
        f"confidence={result.confidence} "
        f"lookahead={result.navigation.lookahead_m:.1f}m"
    )


def run_ui_smoke_test() -> None:
    from tkinter import Tk

    from src.dashboard_ui import AeroReliefNavDashboard

    root = Tk()
    root.geometry("1280x760")
    app = AeroReliefNavDashboard(root, Path(__file__).resolve().parent)
    root.update_idletasks()

    for view in ["Карта", "Корреляция", "Профиль", "VisualNav", "Журнал", "Отчет", "Настройки"]:
        app.show_view(view)
        root.update_idletasks()

    app.show_view("Карта")
    before_score = app.result.score if app.result is not None else None
    event = type("ClickEvent", (), {"x": 320, "y": 220})()
    app._handle_map_mouse_down(event)
    drag_event = type("DragEvent", (), {"x": 520, "y": 260})()
    app.drag_route_point = "end"
    app._handle_map_drag(drag_event)
    app._handle_map_release(drag_event)
    after_score = app.result.score if app.result is not None else None
    root.update_idletasks()
    root.destroy()
    print(
        f"OK ui_views=7 sidebar={len(app.sidebar_labels)} "
        f"map_drag=True route_score_updated={after_score is not None and after_score != before_score}"
    )


def run_batch_analysis(args: argparse.Namespace) -> None:
    root = Path(__file__).resolve().parent
    config = load_config(root / "config.json")
    dem_path = Path(args.dem).expanduser() if args.dem else None
    if dem_path is not None:
        meta_path = dem_path.with_suffix(".json")
        if meta_path.exists():
            try:
                metadata = json.loads(meta_path.read_text(encoding="utf-8"))
                if "cell_size_m" in metadata:
                    config["cell_size_m"] = float(metadata["cell_size_m"])
            except Exception as exc:
                raise SystemExit(f"Cannot read DEM metadata: {exc}") from exc
    if args.absolute_altitude is not None:
        config["absolute_altitude_m"] = float(args.absolute_altitude)
    if args.cell_size is not None:
        config["cell_size_m"] = float(args.cell_size)
    if args.sample_rate is not None:
        config["sample_rate_hz"] = float(args.sample_rate)
    if args.speed_kmh is not None:
        config["fixed_speed_kmh"] = float(args.speed_kmh)
        config.setdefault("navigation", {})["planned_speed_mps"] = float(args.speed_kmh) / 3.6
        analysis = config.setdefault("analysis", {})
        analysis["speed_min_kmh"] = max(1.0, float(args.speed_kmh) * 0.6)
        analysis["speed_max_kmh"] = max(float(args.speed_kmh), float(args.speed_kmh) * 1.4)

    dem = load_dem(dem_path, config)
    if args.nmea:
        records = load_nmea_file(Path(args.nmea).expanduser())
    else:
        records, _ = generate_demo_telemetry(dem, config)
    observed = build_observed_profile(records, float(config["absolute_altitude_m"]))
    timestamps = np.asarray([record.timestamp_s for record in records], dtype=float)

    coords = [args.start_lat, args.start_lon, args.end_lat, args.end_lon]
    if any(value is not None for value in coords):
        if not all(value is not None for value in coords):
            raise SystemExit("For route batch mode pass all start/end lat/lon arguments.")
        if dem_path is None:
            raise SystemExit("Route coordinates require a georeferenced DEM file with JSON metadata.")
        georef = WebMercatorDemGeoref.from_dem_metadata(dem_path, float(config["cell_size_m"]))
        if georef is None and dem_path.suffix.lower() in {".tif", ".tiff"}:
            metadata = inspect_geotiff_metadata(dem_path)
            georef = GeographicDemGeoref.from_metadata(
                metadata,
                display_width_px=int(dem.shape[1]),
                display_height_px=int(dem.shape[0]),
                overview_factor=int(config.get("dem_overview_factor", 1)),
                cell_size_m=float(config["cell_size_m"]),
            )
        if georef is None:
            raise SystemExit("Route coordinates require a georeferenced DEM/GeoTIFF.")
        start_m = georef.lonlat_to_xy_m(float(args.start_lon), float(args.start_lat))
        end_m = georef.lonlat_to_xy_m(float(args.end_lon), float(args.end_lat))
        config["map_metric_scale"] = georef.metric_scale_for_xy_pair(start_m, end_m)
        result = route_result_from_points(
            dem,
            observed,
            start_m,
            end_m,
            config,
            timestamps_s=timestamps,
            speed_mps_override=(float(args.speed_kmh) / 3.6 if args.speed_kmh is not None else None),
        )
    else:
        result = correlate_profile(dem, observed, config, timestamps_s=timestamps)
    output_dir = Path(args.output).expanduser() if args.output else root / "output"
    files = export_analysis(output_dir, dem, result, records, config)
    x, y = result.current_xy_m
    print(
        "OK batch "
        f"score={result.score:.3f} "
        f"confidence={result.confidence} "
        f"azimuth={result.azimuth_deg:.1f}deg "
        f"speed={result.speed_mps:.2f}m/s "
        f"x={x:.1f}m y={y:.1f}m "
        f"lookahead={result.navigation.lookahead_m:.1f}m "
        f"output={output_dir}"
    )
    print("files=" + ",".join(str(path.name) for path in files))


def _load_config_and_dem(args: argparse.Namespace) -> tuple[dict, np.ndarray, Path | None]:
    root = Path(__file__).resolve().parent
    config = load_config(root / "config.json")
    dem_path = Path(args.dem).expanduser() if getattr(args, "dem", None) else None
    if dem_path is not None:
        meta_path = dem_path.with_suffix(".json")
        if meta_path.exists():
            try:
                metadata = json.loads(meta_path.read_text(encoding="utf-8"))
                if "cell_size_m" in metadata:
                    config["cell_size_m"] = float(metadata["cell_size_m"])
            except Exception as exc:
                raise SystemExit(f"Cannot read DEM metadata: {exc}") from exc
    if getattr(args, "absolute_altitude", None) is not None:
        config["absolute_altitude_m"] = float(args.absolute_altitude)
    if getattr(args, "cell_size", None) is not None:
        config["cell_size_m"] = float(args.cell_size)
    if getattr(args, "sample_rate", None) is not None:
        config["sample_rate_hz"] = float(args.sample_rate)
    if getattr(args, "speed_kmh", None) is not None:
        config["fixed_speed_kmh"] = float(args.speed_kmh)
        config.setdefault("navigation", {})["planned_speed_mps"] = float(args.speed_kmh) / 3.6
        analysis = config.setdefault("analysis", {})
        analysis["speed_min_kmh"] = max(1.0, float(args.speed_kmh) * 0.6)
        analysis["speed_max_kmh"] = max(float(args.speed_kmh), float(args.speed_kmh) * 1.4)
    dem = load_dem(dem_path, config) if dem_path is not None else generate_demo_dem(config)
    return config, dem, dem_path


def run_validation(args: argparse.Namespace) -> None:
    config, dem, dem_path = _load_config_and_dem(args)
    rows, offset_info = run_localization_validation(
        dem,
        config,
        cases=int(args.validation_cases),
        seed=int(args.validation_seed),
    )
    print("OK validation")
    print(f"dem={dem_path if dem_path is not None else 'generated_demo'}")
    print(
        "offset "
        f"cell={offset_info['cell_size_m']:.1f}m "
        f"requested_step={offset_info['requested_offset_step_m']:.1f}m "
        f"effective_step={offset_info['effective_offset_step_m']:.1f}m "
        f"candidates={offset_info['offset_candidates']} "
        f"range=[{offset_info['offset_min_m']:.1f},{offset_info['offset_max_m']:.1f}]m"
    )
    print(format_validation_table(rows))

    flat = run_cross_flat_confidence_test(config)
    nav = flat.navigation
    cross = nav.confidence_cross if nav is not None else 0.0
    g_perp = nav.g_perp_bar_sq if nav is not None else 0.0
    print(
        "cross_flat "
        f"confidence={flat.confidence} "
        f"confidence_score={flat.confidence_score:.3f} "
        f"confidence_cross={cross:.3f} "
        f"g_perp_bar_sq={g_perp:.8f} "
        f"score={flat.score:.3f} "
        f"azimuth={flat.azimuth_deg:.1f}"
    )


def run_checkpoint(args: argparse.Namespace) -> None:
    if not args.geotiff:
        raise SystemExit("--checkpoint requires --geotiff")
    if not args.heights:
        raise SystemExit("--checkpoint requires --heights")
    if args.start_x is None or args.start_y is None:
        raise SystemExit("--checkpoint requires --start-x and --start-y")
    if args.azimuth_deg is None:
        raise SystemExit("--checkpoint requires --azimuth-deg")

    root = Path(__file__).resolve().parent
    config = load_config(root / "config.json")
    heights = load_height_lines(Path(args.heights).expanduser())
    output_dir = Path(args.output).expanduser() if args.output else root / "output" / "checkpoint"
    speed_mps = float(args.speed_kmh) / 3.6 if args.speed_kmh is not None else None
    sample_rate_hz = float(args.sample_rate) if args.sample_rate is not None else None
    checkpoint_step_m = args.checkpoint_step_m
    if checkpoint_step_m is None and speed_mps is not None and sample_rate_hz is not None:
        checkpoint_step_m = speed_mps / max(1e-6, sample_rate_hz)
    result = solve_checkpoint_trajectory(
        heights_m=heights,
        geotiff_path=Path(args.geotiff).expanduser(),
        start_x=float(args.start_x),
        start_y=float(args.start_y),
        azimuth_deg=float(args.azimuth_deg),
        coordinate_mode=str(args.coordinate_mode),
        step_m=checkpoint_step_m,
        speed_mps=speed_mps,
        sample_rate_hz=sample_rate_hz,
        max_distance_m=float(args.max_distance_m),
        config=config,
    )
    files = export_checkpoint_result(output_dir, Path(args.geotiff).expanduser(), result)
    speed_label = f"{result.speed_mps:.3f}m/s" if result.speed_mps is not None else "--"
    hz_label = f"{result.sample_rate_hz:.3f}" if result.sample_rate_hz is not None else "--"
    print(
        "OK checkpoint "
        f"points={result.distance_m.size} "
        f"step={result.step_m:.3f}m "
        f"speed={speed_label} "
        f"hz={hz_label} "
        f"distance={result.distance_m[-1]:.1f}m "
        f"score={result.score:.3f} "
        f"start=({result.local_x[0]:.3f},{result.local_y[0]:.3f}) "
        f"end=({result.local_x[-1]:.3f},{result.local_y[-1]:.3f}) "
        f"output={output_dir}"
    )
    print("files=" + ",".join(path.name for path in files))


def run_prepare_map_dem(args: argparse.Namespace) -> None:
    if not args.source_geotiff:
        raise SystemExit("--prepare-map-dem requires --source-geotiff")
    root = Path(__file__).resolve().parent
    source = Path(args.source_geotiff).expanduser()
    output = (
        Path(args.prepared_dem_output).expanduser()
        if args.prepared_dem_output
        else root / "data" / f"{source.stem}_dem.tif"
    )
    info = prepare_dem_from_geotiff(
        source_geotiff=source,
        output_tif=output,
        project_root=root,
        zoom=int(args.terrain_zoom),
        max_pixels=int(args.max_dem_pixels),
    )
    print(
        "OK prepare-map-dem "
        f"output={output} "
        f"size={info['width']}x{info['height']} "
        f"elev=[{info['min_elevation_m']:.1f},{info['max_elevation_m']:.1f}]m "
        f"bbox=({info['west_lon']:.6f},{info['south_lat']:.6f}).."
        f"({info['east_lon']:.6f},{info['north_lat']:.6f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="МАВЕРИК local terrain-navigation dashboard"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run a non-GUI algorithm smoke test",
    )
    parser.add_argument(
        "--ui-smoke",
        action="store_true",
        help="run a short Tk UI navigation smoke test",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="run file/demo analysis without opening the GUI",
    )
    parser.add_argument(
        "--validate-localization",
        action="store_true",
        help="generate secret routes and print blind localization errors",
    )
    parser.add_argument(
        "--checkpoint",
        action="store_true",
        help="solve checkpoint input: heights txt + GeoTIFF + start x/y + azimuth",
    )
    parser.add_argument(
        "--prepare-map-dem",
        action="store_true",
        help="build an elevation GeoTIFF DEM from a georeferenced RGB map GeoTIFF bbox",
    )
    parser.add_argument("--dem", help="DEM file for --batch (.npy, .csv, .txt, .tif, .tiff)")
    parser.add_argument("--nmea", help="NMEA radio-altimeter file for --batch")
    parser.add_argument("--output", help="output directory for --batch")
    parser.add_argument("--absolute-altitude", type=float, help="absolute flight altitude, meters")
    parser.add_argument("--cell-size", type=float, help="DEM cell size, meters")
    parser.add_argument("--sample-rate", type=float, help="fallback NMEA sample rate, Hz")
    parser.add_argument("--speed-kmh", type=float, help="planned/known route speed, km/h")
    parser.add_argument("--start-lat", type=float, help="route start latitude for --batch")
    parser.add_argument("--start-lon", type=float, help="route start longitude for --batch")
    parser.add_argument("--end-lat", type=float, help="route end latitude for --batch")
    parser.add_argument("--end-lon", type=float, help="route end longitude for --batch")
    parser.add_argument("--validation-cases", type=int, default=5, help="number of secret validation routes")
    parser.add_argument("--validation-seed", type=int, default=2026, help="secret route RNG seed")
    parser.add_argument("--geotiff", help="GeoTIFF terrain map for --checkpoint")
    parser.add_argument("--heights", help="text file with one terrain height in meters per line for --checkpoint")
    parser.add_argument("--start-x", type=float, help="checkpoint start x in GeoTIFF map coordinates")
    parser.add_argument("--start-y", type=float, help="checkpoint start y in GeoTIFF map coordinates")
    parser.add_argument("--azimuth-deg", type=float, help="checkpoint direction relative to north, degrees")
    parser.add_argument(
        "--coordinate-mode",
        choices=["map", "pixel"],
        default="map",
        help="interpret checkpoint start x/y as GeoTIFF map coordinates or pixel coordinates",
    )
    parser.add_argument("--checkpoint-step-m", type=float, help="known distance between height samples, meters")
    parser.add_argument("--max-distance-m", type=float, default=10_000.0, help="checkpoint max trajectory length")
    parser.add_argument("--source-geotiff", help="source RGB/georeferenced GeoTIFF for --prepare-map-dem")
    parser.add_argument("--prepared-dem-output", help="output elevation GeoTIFF for --prepare-map-dem")
    parser.add_argument("--terrain-zoom", type=int, default=15, help="Terrarium elevation tile zoom for --prepare-map-dem")
    parser.add_argument("--max-dem-pixels", type=int, default=12_000_000, help="max output pixels for --prepare-map-dem")
    args = parser.parse_args()

    if args.smoke:
        run_smoke_test()
        return
    if args.ui_smoke:
        run_ui_smoke_test()
        return
    if args.batch:
        run_batch_analysis(args)
        return
    if args.validate_localization:
        run_validation(args)
        return
    if args.checkpoint:
        run_checkpoint(args)
        return
    if args.prepare_map_dem:
        run_prepare_map_dem(args)
        return

    try:
        from src.dashboard_ui import run_dashboard
    except ModuleNotFoundError as exc:
        if exc.name == "_tkinter":
            raise SystemExit(
                "Tkinter is not available in this Python. "
                "Use the project venv created with Python 3.13, or run --batch/--smoke."
            ) from exc
        raise

    run_dashboard(Path(__file__).resolve().parent)


if __name__ == "__main__":
    main()
