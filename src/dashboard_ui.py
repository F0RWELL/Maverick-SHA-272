from __future__ import annotations

import json
import math
import queue
import threading
import time
from pathlib import Path
from tkinter import BOTH, DISABLED, END, LEFT, NORMAL, RIGHT, X, Canvas, Entry, Frame, Label, Listbox, StringVar, Tk, filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageTk

from .checkpoint_solver import load_height_lines
from .dem_loader import load_dem, sample_dem, save_dem
from .geospatial import GeographicDemGeoref, WebMercatorDemGeoref
from .geotiff_loader import inspect_geotiff_metadata
from .kalman_filter import CrossTrackKalman
from .nmea_generator import generate_gpgga_radio
from .nmea_parser import RadioAltimeterRecord, load_nmea_file
from .relief_profile import build_observed_profile, path_xy
from .report import export_analysis, heatmap_image, terrain_image
from .srtm_loader import scan_srtm_zip
from .telemetry_loader import (
    demo_distances_m,
    generate_demo_telemetry,
    radio_altimeter_error_m,
    save_nmea,
    save_telemetry_csv,
)
from .terrain_tiles import TerrainTileSource, WebMapTileSource
from .terrain_correlator import CorrelationResult, correlate_profile, route_result_from_points
from .utils import ensure_dir, load_config
from .visual_matcher import match_visual


BG = "#070b18"
TOP_BG = "#050916"
SIDEBAR_BG = "#090f20"
SIDEBAR_ACTIVE = "#151a3c"
PANEL = "#0d1629"
PANEL_2 = "#131f39"
CARD_BG = "#101b33"
CARD_BG_ALT = "#12172f"
BORDER = "#263859"
BORDER_HOT = "#3c79ff"
TEXT = "#eef6ff"
MUTED = "#94a9c8"
CYAN = "#24e6ff"
MAGENTA = "#d65cff"
VIOLET = "#7f63ff"
BLUE = "#3c8dff"
YELLOW = "#ffd166"
GREEN = "#2df28d"
RED = "#ff4f73"


def _hex_rgb(value: str) -> tuple[int, int, int]:
    raw = value.strip().lstrip("#")
    return int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)


def _blend_hex(a: str, b: str, t: float) -> str:
    ar, ag, ab = _hex_rgb(a)
    br, bg, bb = _hex_rgb(b)
    t = max(0.0, min(1.0, float(t)))
    return f"#{int(ar + (br - ar) * t):02x}{int(ag + (bg - ag) * t):02x}{int(ab + (bb - ab) * t):02x}"


class AeroReliefNavDashboard:
    def __init__(self, root: Tk, project_root: Path) -> None:
        self.root = root
        self.project_root = project_root
        self.base_config = load_config(project_root / "config.json")
        self.config = dict(self.base_config)
        self.dem = load_dem(None, self.config)
        self.dem_fallback_m = float(np.nanmedian(self.dem))
        self.dem_min_m = float(np.nanmin(self.dem))
        self.dem_max_m = float(np.nanmax(self.dem))
        self.records, self.nmea_lines = generate_demo_telemetry(self.dem, self.config)
        self.ui_queue: queue.Queue = queue.Queue()
        self.result: CorrelationResult | None = None
        self.analysis_running = False
        self.live_file: Path | None = None
        self.live_active = False
        self.last_live_size = -1
        self.active_view = "Карта"
        self.map_cursor_m: tuple[float, float] | None = None
        self.route_start_m: tuple[float, float]
        self.route_end_m: tuple[float, float]
        self.drag_route_point: str | None = None
        self.pan_start_px: tuple[int, int] | None = None
        self.pan_start_center_m: tuple[float, float] | None = None
        self.route_user_modified = False
        self.map_zoom = 1.0
        self.map_center_m: tuple[float, float]
        self.terrain_image_cache: Image.Image | None = None
        self.terrain_image_cache_shape: tuple[int, int] | None = None
        self.tile_source: TerrainTileSource | None = None
        self.georef: WebMercatorDemGeoref | GeographicDemGeoref | None = None
        self.web_map_source: WebMapTileSource | None = None
        self.tile_prefetch_running = False
        self.tile_prefetch_key: tuple[int, int, int, int, int] | None = None
        self.osm_prefetch_running = False
        self.osm_prefetch_key: tuple[int, int, int, int, int] | None = None
        self.map_lod_label = "DEM overview"
        self.manual_speed_mps: float | None = None
        self.redraw_after_id: str | None = None
        self.flight_active = False
        self.flight_paused = False
        self.flight_after_id: str | None = None
        self.flight_started_wall_s = 0.0
        self.flight_elapsed_s = 0.0
        self.flight_distance_m = 0.0
        self.flight_current_m: tuple[float, float] | None = None
        self.flight_plan_current_m: tuple[float, float] | None = None
        self.flight_trail_m: list[tuple[float, float]] = []
        self.flight_est_trail_m: list[tuple[float, float]] = []
        self.flight_actual_distances_m: list[float] = [0.0]
        self.flight_actual_offsets_m: list[float] = [0.0]
        self.flight_cross_track_m = 0.0
        self.flight_cross_rate_mps = 0.0
        self.flight_wind_mps = 0.0
        self.cross_track_filter = self._new_cross_track_filter()
        self.filtered_cross_track_m = 0.0
        self.filtered_cross_rate_mps = 0.0
        self.kalman_last_time_s: float | None = None
        self.flight_profile_records: list[RadioAltimeterRecord] = []
        self.reference_profile_distances_m = np.asarray([], dtype=float)
        self.reference_profile_m = np.asarray([], dtype=float)
        self.actual_profile_distances_m = np.asarray([], dtype=float)
        self.actual_profile_m = np.asarray([], dtype=float)
        self.loaded_heights_distances_m = np.asarray([], dtype=float)
        self.loaded_heights_m = np.asarray([], dtype=float)
        self.loaded_heights_path: Path | None = None
        self.flight_auto_follow = True
        self.flight_correlation_running = False
        self.flight_correlation_request_id = 0
        self.flight_last_correlation_distance_m = -1.0e12
        self.flight_last_correlation_points = 0
        self.analysis_request_id = 0
        self.sidebar_labels: dict[str, Label] = {}
        self.map_zoom_hitboxes: dict[str, tuple[int, int, int, int]] = {}
        self._set_demo_route_points()
        self._reset_map_view()
        self._build_reference_profile()

        self.main_image_ref: ImageTk.PhotoImage | None = None
        self.map_image_ref: ImageTk.PhotoImage | None = None
        self.heatmap_image_ref: ImageTk.PhotoImage | None = None
        self.vars = {
            "speed": StringVar(value="-- км/ч"),
            "track": StringVar(value="--°"),
            "azimuth": StringVar(value="--°"),
            "score": StringVar(value="--"),
            "confidence": StringVar(value="DEMO"),
            "conf_detail": StringVar(value="ρ -- gap -- cross -- route --"),
            "coords": StringVar(value="x=-- м, y=-- м"),
            "distance": StringVar(value="-- м"),
            "deviation": StringVar(value="-- м"),
            "lookahead": StringVar(value="-- м"),
            "cmd": StringVar(value="--°"),
            "margin": StringVar(value="--"),
            "final_metric": StringVar(value="-- м"),
            "map_layer": StringVar(value="DEM"),
            "flight": StringVar(value="стоп"),
            "mode": StringVar(value="Demo/File"),
            "status": StringVar(value="GNSS: недоступен"),
            "freq": StringVar(value=f"Частота: {self.config['sample_rate_hz']:.0f} Гц"),
        }
        self.case_vars = {
            "start_lat": StringVar(value=""),
            "start_lon": StringVar(value=""),
            "end_lat": StringVar(value=""),
            "end_lon": StringVar(value=""),
            "speed_kmh": StringVar(value=f"{float(self.config.get('fixed_speed_kmh', 40.0)):.0f}"),
            "absolute_altitude_m": StringVar(value=f"{float(self.config['absolute_altitude_m']):.0f}"),
            "sample_rate_hz": StringVar(value=f"{float(self.config['sample_rate_hz']):.0f}"),
            "azimuth_deg": StringVar(value=f"{float(self.config.get('demo', {}).get('true_azimuth_deg', 74.0)):.0f}"),
            "time_scale": StringVar(value="3600"),
            "sim_drift_m": StringVar(value="20000"),
        }

        self.root.title("МАВЕРИК")
        self.root.geometry("1500x860")
        self.root.minsize(1280, 720)
        self.root.configure(bg=BG)

        self._configure_style()
        self._build_layout()
        self._log("Demo DEM и NMEA сгенерированы в памяти")
        self._redraw_all()
        self._poll_ui_queue()

    def _configure_style(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "TButton",
            background=PANEL_2,
            foreground=TEXT,
            bordercolor=BORDER,
            lightcolor=PANEL_2,
            darkcolor=PANEL_2,
            focusthickness=0,
            focuscolor=PANEL_2,
            padding=(12, 7),
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "TButton",
            background=[("active", "#1b3158"), ("pressed", "#0e1b33"), ("disabled", "#0a1222")],
            foreground=[("disabled", "#66758c")],
            bordercolor=[("active", CYAN), ("pressed", VIOLET)],
        )
        style.configure(
            "Primary.TButton",
            background="#245dff",
            foreground="#ffffff",
            bordercolor=BLUE,
            lightcolor="#245dff",
            darkcolor="#245dff",
            padding=(14, 8),
        )
        style.map("Primary.TButton", background=[("active", "#2fcbff"), ("pressed", "#1742c8")])
        style.configure(
            "Accent.TButton",
            background="#651b9b",
            foreground="#ffffff",
            bordercolor=MAGENTA,
            lightcolor="#651b9b",
            darkcolor="#651b9b",
            padding=(14, 8),
        )
        style.map("Accent.TButton", background=[("active", "#d65cff"), ("pressed", "#4d147a")])
        style.configure(
            "Tool.TButton",
            background="#0f1b31",
            foreground=TEXT,
            bordercolor="#395172",
            lightcolor="#0f1b31",
            darkcolor="#0f1b31",
            padding=(10, 7),
        )
        style.map("Tool.TButton", background=[("active", "#16294d"), ("pressed", "#0b1427")])
        style.configure(
            "Arrow.TButton",
            background="#0c1428",
            foreground=CYAN,
            bordercolor="#36577d",
            lightcolor="#0c1428",
            darkcolor="#0c1428",
            padding=(8, 7),
        )
        style.map("Arrow.TButton", background=[("active", "#19345a"), ("pressed", "#0b1324")])
        style.configure(
            "TEntry",
            fieldbackground="#f7fbff",
            foreground="#07111f",
            bordercolor="#6b7fa0",
            lightcolor="#f7fbff",
            darkcolor="#f7fbff",
            insertcolor="#07111f",
            padding=(7, 5),
        )
        style.map("TEntry", bordercolor=[("focus", CYAN)])
        style.configure("TCombobox", fieldbackground=PANEL, background=PANEL, foreground=TEXT, arrowcolor=TEXT)
        style.configure("Vertical.TScrollbar", background=PANEL_2, troughcolor=BG, bordercolor=BORDER, arrowcolor=CYAN)

    def _button_style(self, text: str) -> str:
        if text in {"Запустить анализ", "Старт"}:
            return "Primary.TButton"
        if text in {"Загрузить DEM", "Загрузить NMEA", "Загрузить высоты", "Экспорт"}:
            return "Accent.TButton"
        if text in {"←", "↑", "↓", "→", "Масштаб -", "Масштаб 100%", "Масштаб +"}:
            return "Arrow.TButton"
        return "Tool.TButton"

    def _make_dark_entry(self, parent: Frame, variable: StringVar, width: int = 14) -> Entry:
        entry = Entry(
            parent,
            textvariable=variable,
            width=width,
            bg="#0a1328",
            fg=TEXT,
            insertbackground=CYAN,
            selectbackground=VIOLET,
            selectforeground="#ffffff",
            relief="flat",
            borderwidth=0,
            highlightthickness=1,
            highlightbackground="#2e4770",
            highlightcolor=CYAN,
            font=("Segoe UI", 11),
        )
        entry.pack(fill=X, ipady=7)
        return entry

    def _build_layout(self) -> None:
        top = Frame(self.root, bg=TOP_BG, height=50, highlightbackground="#1f3356", highlightthickness=1)
        top.pack(side="top", fill=X)
        Label(top, text="МАВЕРИК", bg=TOP_BG, fg=TEXT, font=("Segoe UI", 15, "bold")).pack(side=LEFT, padx=(18, 8))
        Label(top, text="RELIEF NAV", bg=TOP_BG, fg=CYAN, font=("Segoe UI", 8, "bold")).pack(side=LEFT, padx=(0, 18))
        for var, color in [
            ("status", RED),
            ("mode", CYAN),
            ("freq", GREEN),
        ]:
            Label(top, textvariable=self.vars[var], bg="#101a2f", fg=color, font=("Segoe UI", 9, "bold"), padx=12, pady=5).pack(side=LEFT, padx=5)
        Label(top, text="Read-only analytics", bg=TOP_BG, fg=MUTED, font=("Segoe UI", 9)).pack(side=RIGHT, padx=18)

        body = Frame(self.root, bg=BG)
        body.pack(side="top", fill=BOTH, expand=True)

        sidebar = Frame(body, bg=SIDEBAR_BG, width=154, highlightbackground="#162542", highlightthickness=1)
        sidebar.pack(side=LEFT, fill="y")
        sidebar.pack_propagate(False)
        for item in ["Карта", "Корреляция", "Профиль", "VisualNav", "Журнал", "Отчет", "Настройки"]:
            label = Label(
                sidebar,
                text=item,
                bg=SIDEBAR_BG,
                fg=TEXT,
                anchor="w",
                padx=20,
                pady=16,
                font=("Segoe UI", 10, "bold"),
                cursor="hand2",
            )
            label.pack(fill=X, pady=(0, 1))
            label.bind("<Button-1>", lambda _event, name=item: self.show_view(name))
            label.bind("<Enter>", lambda _event, widget=label: widget.configure(bg="#111d38", fg=CYAN))
            label.bind("<Leave>", lambda _event: self._update_sidebar_styles())
            self.sidebar_labels[item] = label
        self._update_sidebar_styles()
        Label(sidebar, text="Система активна\nТолько чтение", bg=SIDEBAR_BG, fg=GREEN, justify=LEFT, font=("Segoe UI", 9, "bold")).pack(side="bottom", fill=X, padx=14, pady=18)

        right_shell = Frame(body, bg=BG, width=540)
        right_shell.pack(side=RIGHT, fill="y", padx=(0, 10), pady=10)
        right_shell.pack_propagate(False)

        right_canvas = Canvas(right_shell, bg=BG, highlightthickness=0, borderwidth=0)
        right_scrollbar = ttk.Scrollbar(right_shell, orient="vertical", command=right_canvas.yview)
        right_canvas.configure(yscrollcommand=right_scrollbar.set)
        right_scrollbar.pack(side=RIGHT, fill="y")
        right_canvas.pack(side=LEFT, fill=BOTH, expand=True)

        right = Frame(right_canvas, bg=BG)
        right_window = right_canvas.create_window((0, 0), window=right, anchor="nw")

        def update_right_scrollregion(_event=None) -> None:
            right_canvas.configure(scrollregion=right_canvas.bbox("all"))

        def update_right_width(event) -> None:
            right_canvas.itemconfigure(right_window, width=event.width)

        def wheel_right(event) -> None:
            delta = int(getattr(event, "delta", 0) or 0)
            if delta:
                right_canvas.yview_scroll(int(-1 * (delta / 120)), "units")

        right.bind("<Configure>", update_right_scrollregion)
        right_canvas.bind("<Configure>", update_right_width)
        right_canvas.bind("<MouseWheel>", wheel_right)
        right.bind("<MouseWheel>", wheel_right)

        center = Frame(body, bg=BG)
        center.pack(side=LEFT, fill=BOTH, expand=True, padx=10, pady=10)

        self.map_canvas = Canvas(center, bg=PANEL, height=360, highlightbackground="#29466e", highlightthickness=1)
        self.map_canvas.pack(fill=BOTH, expand=True)
        self.map_canvas.bind("<Button-1>", self._handle_map_mouse_down)
        self.map_canvas.bind("<Double-Button-1>", self.zoom_in_map)
        self.map_canvas.bind("<B1-Motion>", self._handle_map_drag)
        self.map_canvas.bind("<ButtonRelease-1>", self._handle_map_release)
        self.map_canvas.bind("<MouseWheel>", self._handle_map_wheel)
        self.map_canvas.bind("<Button-4>", self.zoom_in_map)
        self.map_canvas.bind("<Button-5>", self.zoom_out_map)

        self.profile_canvas = Canvas(center, bg=PANEL, height=210, highlightbackground="#29466e", highlightthickness=1)
        self.profile_canvas.pack(fill=X, pady=(10, 0))

        controls = Frame(center, bg=BG)
        controls.pack(fill=X, pady=(10, 0))
        primary_controls = Frame(controls, bg=BG)
        primary_controls.pack(fill=X)
        nav_controls = Frame(controls, bg=BG)
        nav_controls.pack(fill=X, pady=(6, 0))
        for text, command in [
            ("Загрузить DEM", self.load_dem_file),
            ("Загрузить NMEA", self.load_nmea),
            ("Загрузить высоты", self.load_heights_txt),
            ("Demo reset", self.reset_demo),
            ("Запустить анализ", self.run_analysis),
            ("Live file", self.toggle_live_file),
            ("Экспорт", self.export_report),
            ("OSM/DEM", self.toggle_map_layer),
        ]:
            ttk.Button(primary_controls, text=text, command=command, style=self._button_style(text)).pack(side=LEFT, padx=(0, 8), pady=2)
        for text, command in [
            ("Масштаб -", self.zoom_out_map),
            ("Масштаб 100%", self.reset_map_zoom),
            ("Масштаб +", self.zoom_in_map),
            ("←", lambda: self.pan_map_by(-0.25, 0.0)),
            ("↑", lambda: self.pan_map_by(0.0, -0.25)),
            ("↓", lambda: self.pan_map_by(0.0, 0.25)),
            ("→", lambda: self.pan_map_by(0.25, 0.0)),
        ]:
            ttk.Button(nav_controls, text=text, command=command, style=self._button_style(text)).pack(side=LEFT, padx=(0, 8), pady=2)

        self._build_case_input_panel(right)
        self._build_telemetry_panel(right)
        self.heatmap_canvas = Canvas(right, bg=PANEL, height=190, highlightbackground="#29466e", highlightthickness=1)
        self.heatmap_canvas.pack(fill=X, pady=(10, 0))

        self.log_list = Listbox(right, bg="#081121", fg="#d4e7ff", height=9, borderwidth=0, highlightbackground="#29466e", highlightthickness=1, font=("Consolas", 9), selectbackground=VIOLET, selectforeground="#ffffff")
        self.log_list.pack(fill=X, pady=(10, 0))

        def bind_right_wheel(widget) -> None:
            widget.bind("<MouseWheel>", wheel_right, add="+")
            for child in widget.winfo_children():
                bind_right_wheel(child)

        bind_right_wheel(right_shell)
        self.root.after(100, update_right_scrollregion)

        self.root.bind("<Configure>", lambda _event: self._schedule_redraw_all())

    def show_view(self, name: str) -> None:
        self.active_view = name
        self._update_sidebar_styles()
        self._redraw_all()

    def _update_sidebar_styles(self) -> None:
        for name, label in self.sidebar_labels.items():
            active = name == self.active_view
            label.configure(
                bg=SIDEBAR_ACTIVE if active else SIDEBAR_BG,
                fg=CYAN if active else "#cbd8eb",
                font=("Segoe UI", 10, "bold" if active else "normal"),
            )

    def _map_size_m(self) -> tuple[float, float]:
        dem_h, dem_w = self.dem.shape
        cell = float(self.config["cell_size_m"])
        return dem_w * cell, dem_h * cell

    def _reset_map_view(self) -> None:
        map_w_m, map_h_m = self._map_size_m()
        self.map_zoom = 1.0
        self.map_center_m = (map_w_m / 2.0, map_h_m / 2.0)

    def _canvas_size(self) -> tuple[int, int]:
        if not hasattr(self, "map_canvas"):
            return 1000, 600
        return max(1, self.map_canvas.winfo_width()), max(1, self.map_canvas.winfo_height())

    def _base_m_per_px(self, width: int, height: int) -> float:
        map_w_m, map_h_m = self._map_size_m()
        return max(map_w_m / max(1, width), map_h_m / max(1, height))

    def _view_span_m(self, width: int, height: int) -> tuple[float, float]:
        m_per_px = self._base_m_per_px(width, height) / max(1.0, self.map_zoom)
        return width * m_per_px, height * m_per_px

    def _visible_bounds_m(self, width: int | None = None, height: int | None = None) -> tuple[float, float, float, float]:
        if width is None or height is None:
            width, height = self._canvas_size()
        map_w_m, map_h_m = self._map_size_m()
        view_w, view_h = self._view_span_m(width, height)
        cx, cy = self.map_center_m
        if view_w >= map_w_m:
            cx = map_w_m / 2.0
        else:
            cx = max(view_w / 2.0, min(map_w_m - view_w / 2.0, cx))
        if view_h >= map_h_m:
            cy = map_h_m / 2.0
        else:
            cy = max(view_h / 2.0, min(map_h_m - view_h / 2.0, cy))
        self.map_center_m = (cx, cy)
        return cx - view_w / 2.0, cy - view_h / 2.0, cx + view_w / 2.0, cy + view_h / 2.0

    def _map_rect_px(self, width: int, height: int) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = self._visible_bounds_m(width, height)
        map_w_m, map_h_m = self._map_size_m()
        span_w = max(1e-6, x1 - x0)
        span_h = max(1e-6, y1 - y0)
        rect_x0 = max(0, min(width, int(round((0.0 - x0) / span_w * width))))
        rect_y0 = max(0, min(height, int(round((0.0 - y0) / span_h * height))))
        rect_x1 = max(0, min(width, int(round((map_w_m - x0) / span_w * width))))
        rect_y1 = max(0, min(height, int(round((map_h_m - y0) / span_h * height))))
        return rect_x0, rect_y0, max(1, rect_x1 - rect_x0), max(1, rect_y1 - rect_y0)

    def _map_to_px(self, point_m: tuple[float, float], width: int, height: int) -> tuple[float, float]:
        x0, y0, x1, y1 = self._visible_bounds_m(width, height)
        return (
            (point_m[0] - x0) / max(1e-6, x1 - x0) * width,
            (point_m[1] - y0) / max(1e-6, y1 - y0) * height,
        )

    def _terrain_image(self) -> Image.Image:
        dem_shape = (self.dem.shape[1], self.dem.shape[0])
        if self.terrain_image_cache is None or self.terrain_image_cache_shape != dem_shape:
            self.terrain_image_cache = terrain_image(self.dem)
            self.terrain_image_cache_shape = dem_shape
        return self.terrain_image_cache

    def _map_background_image(
        self,
        bounds_m: tuple[float, float, float, float],
        rect_w: int,
        rect_h: int,
    ) -> Image.Image:
        x0_m, y0_m, x1_m, y1_m = bounds_m
        dem_h, dem_w = self.dem.shape
        cell = float(self.config["cell_size_m"])
        map_w_m = dem_w * cell
        map_h_m = dem_h * cell
        self.map_lod_label = "Local DEM"

        if self.vars.get("map_layer") is not None and self.vars["map_layer"].get() == "OSM" and self.web_map_source is not None:
            osm_layer = self.web_map_source.render(bounds_m, rect_w, rect_h)
            if osm_layer is not None:
                self.map_lod_label = osm_layer.label
                return osm_layer.image
            if self._schedule_osm_prefetch(bounds_m, rect_w, rect_h):
                self.map_lod_label = "Loading OSM tiles; Local DEM"
            else:
                self.map_lod_label = "OSM unavailable here; Local DEM"

        if self.tile_source is not None and self.map_zoom > 6.0:
            tile_layer = self.tile_source.render(bounds_m, cell, rect_w, rect_h, allow_download=False)
            if tile_layer is not None:
                self.map_lod_label = tile_layer.label
                return tile_layer.image
            if self._schedule_tile_prefetch(bounds_m, cell, rect_w, rect_h):
                self.map_lod_label = "Loading detailed tiles"

        if self.map_zoom <= 1.05:
            base_image = self._terrain_image()
            base_w, base_h = base_image.size
            left = max(0, min(base_w - 1, int(x0_m / map_w_m * base_w)))
            top = max(0, min(base_h - 1, int(y0_m / map_h_m * base_h)))
            right = max(left + 1, min(base_w, int(math.ceil(x1_m / map_w_m * base_w))))
            bottom = max(top + 1, min(base_h, int(math.ceil(y1_m / map_h_m * base_h))))
            image = base_image.crop((left, top, right, bottom))
        else:
            left = max(0, min(dem_w - 1, int(math.floor(x0_m / cell))))
            top = max(0, min(dem_h - 1, int(math.floor(y0_m / cell))))
            right = max(left + 1, min(dem_w, int(math.ceil(x1_m / cell))))
            bottom = max(top + 1, min(dem_h, int(math.ceil(y1_m / cell))))
            crop = self.dem[top:bottom, left:right]
            max_pixels = max(180_000, min(1_200_000, rect_w * rect_h * 2))
            image = terrain_image(crop, max_pixels=max_pixels)

        source_px_per_screen_px = image.width / max(1, rect_w)
        if source_px_per_screen_px < 0.7 and self.map_zoom > 8.0:
            resample = Image.Resampling.NEAREST
            self.map_lod_label = "Local DEM cells"
        else:
            resample = Image.Resampling.LANCZOS if image.width >= rect_w or image.height >= rect_h else Image.Resampling.BICUBIC
        image = image.resize((rect_w, rect_h), resample)
        return image.filter(ImageFilter.UnsharpMask(radius=1.1, percent=120, threshold=2))

    def _schedule_tile_prefetch(
        self,
        bounds_m: tuple[float, float, float, float],
        cell_size_m: float,
        rect_w: int,
        rect_h: int,
    ) -> bool:
        source = self.tile_source
        if source is None or self.tile_prefetch_running:
            return False
        window = source.tile_window(bounds_m, cell_size_m, rect_w, rect_h)
        if window is None:
            return False
        key = (window.target_zoom, window.tile_col0, window.tile_row0, window.tile_col1, window.tile_row1)
        if key == self.tile_prefetch_key:
            return False

        self.tile_prefetch_running = True
        self.tile_prefetch_key = key
        bounds_snapshot = tuple(bounds_m)

        def worker() -> None:
            loaded = 0
            try:
                loaded = source.prefetch(bounds_snapshot, cell_size_m, rect_w, rect_h)
            finally:
                def done() -> None:
                    self.tile_prefetch_running = False
                    if loaded > 0 and self.active_view == "Карта":
                        self._draw_map()

                try:
                    self.root.after(0, done)
                except RuntimeError:
                    pass

        threading.Thread(target=worker, daemon=True).start()
        return True

    def _schedule_osm_prefetch(
        self,
        bounds_m: tuple[float, float, float, float],
        rect_w: int,
        rect_h: int,
    ) -> bool:
        source = self.web_map_source
        if source is None or self.osm_prefetch_running:
            return False
        key = source.prefetch_key(bounds_m, rect_w, rect_h)
        if key is None or key == self.osm_prefetch_key:
            return False

        self.osm_prefetch_running = True
        self.osm_prefetch_key = key
        bounds_snapshot = tuple(bounds_m)

        def worker() -> None:
            loaded = 0
            try:
                loaded = source.prefetch(bounds_snapshot, rect_w, rect_h)
            finally:
                def done() -> None:
                    self.osm_prefetch_running = False
                    if loaded > 0 and self.active_view == "Карта" and self.vars["map_layer"].get() == "OSM":
                        self._draw_map()

                try:
                    self.root.after(0, done)
                except RuntimeError:
                    pass

        threading.Thread(target=worker, daemon=True).start()
        return True

    def _max_map_zoom(self) -> float:
        width, height = self._canvas_size()
        cell = float(self.config["cell_size_m"])
        target_m_per_px = max(0.8, cell / 512.0)
        return max(32.0, min(4096.0, self._base_m_per_px(width, height) / max(1e-6, target_m_per_px)))

    def _nice_grid_step(self, span_m: float) -> float:
        raw = max(span_m / 6.0, 1.0)
        base = 10 ** math.floor(math.log10(raw))
        for multiplier in (1, 2, 5, 10):
            step = base * multiplier
            if raw <= step:
                return step
        return base * 10

    def _draw_dem_lod_details(
        self,
        draw: ImageDraw.ImageDraw,
        bounds_m: tuple[float, float, float, float],
        map_bounds_m: tuple[float, float, float, float],
        canvas_size: tuple[int, int],
        rect: tuple[int, int, int, int],
        to_px,
    ) -> None:
        x0_m, y0_m, x1_m, y1_m = bounds_m
        width, height = canvas_size
        rect_x, rect_y, rect_w, rect_h = rect
        cell = float(self.config["cell_size_m"])
        cell_px = min(
            cell * width / max(1e-6, x1_m - x0_m),
            cell * height / max(1e-6, y1_m - y0_m),
        )
        if cell_px < 2.0:
            return

        dem_h, dem_w = self.dem.shape
        left = max(0, min(dem_w - 1, int(math.floor(map_bounds_m[0] / cell))))
        top = max(0, min(dem_h - 1, int(math.floor(map_bounds_m[1] / cell))))
        right = max(left + 1, min(dem_w, int(math.ceil(map_bounds_m[2] / cell))))
        bottom = max(top + 1, min(dem_h, int(math.ceil(map_bounds_m[3] / cell))))
        visible_cells = max(1, (right - left) * (bottom - top))

        if cell_px >= 2.5 and visible_cells <= 450_000:
            crop = self.dem[top:bottom, left:right]
            finite = crop[np.isfinite(crop)]
            if finite.size:
                levels = np.linspace(float(np.percentile(finite, 8)), float(np.percentile(finite, 94)), 7)[1:-1]
                for level in levels:
                    mask = crop >= level
                    vertical = np.argwhere(mask[:, 1:] != mask[:, :-1])
                    horizontal = np.argwhere(mask[1:, :] != mask[:-1, :])
                    step = max(1, (len(vertical) + len(horizontal)) // 2600)
                    for y, x in vertical[::step]:
                        px, py = to_px((left + x + 1.0) * cell, (top + y + 0.5) * cell)
                        if rect_x <= px <= rect_x + rect_w and rect_y <= py <= rect_y + rect_h:
                            draw.point((px, py), fill=(255, 255, 255, 105))
                    for y, x in horizontal[::step]:
                        px, py = to_px((left + x + 0.5) * cell, (top + y + 1.0) * cell)
                        if rect_x <= px <= rect_x + rect_w and rect_y <= py <= rect_y + rect_h:
                            draw.point((px, py), fill=(255, 255, 255, 105))

        if cell_px >= 18.0 and (right - left + bottom - top) <= 600:
            for col in range(left, right + 1):
                x, _ = to_px(col * cell, map_bounds_m[1])
                if rect_x <= x <= rect_x + rect_w:
                    draw.line((x, rect_y, x, rect_y + rect_h), fill=(5, 12, 18, 72), width=1)
            for row in range(top, bottom + 1):
                _, y = to_px(map_bounds_m[0], row * cell)
                if rect_y <= y <= rect_y + rect_h:
                    draw.line((rect_x, y, rect_x + rect_w, y), fill=(5, 12, 18, 72), width=1)

        if cell_px >= 58.0 and visible_cells <= 1600:
            label_step = max(1, int(72 / max(1, cell_px)))
            for row in range(top, bottom, label_step):
                for col in range(left, right, label_step):
                    px, py = to_px((col + 0.5) * cell, (row + 0.5) * cell)
                    if rect_x + 20 <= px <= rect_x + rect_w - 20 and rect_y + 10 <= py <= rect_y + rect_h - 10:
                        value = float(self.dem[row, col])
                        draw.rectangle((px - 20, py - 8, px + 20, py + 9), fill=(4, 12, 18, 125))
                        draw.text((px - 15, py - 7), f"{value:.0f}", fill=(236, 244, 250, 210))

    def _draw_drone_model(
        self,
        draw: ImageDraw.ImageDraw,
        px: float,
        py: float,
        azimuth_deg: float,
    ) -> None:
        angle = math.radians(float(azimuth_deg))
        sin_a = math.sin(angle)
        cos_a = math.cos(angle)

        def rot(local_x: float, local_y: float) -> tuple[float, float]:
            return (
                px + local_x * cos_a + local_y * sin_a,
                py + local_x * sin_a - local_y * cos_a,
            )

        arm = 17.0
        body = [rot(0, -18), rot(8, 6), rot(0, 11), rot(-8, 6)]
        arm_points = [rot(-arm, -arm), rot(arm, arm), rot(-arm, arm), rot(arm, -arm)]
        draw.line((*arm_points[0], *arm_points[1]), fill=(5, 18, 22, 235), width=7)
        draw.line((*arm_points[2], *arm_points[3]), fill=(5, 18, 22, 235), width=7)
        draw.line((*arm_points[0], *arm_points[1]), fill=(210, 245, 250, 230), width=3)
        draw.line((*arm_points[2], *arm_points[3]), fill=(210, 245, 250, 230), width=3)
        for rotor in arm_points:
            rx, ry = rotor
            draw.ellipse((rx - 7, ry - 7, rx + 7, ry + 7), fill=(3, 14, 18, 225), outline=(255, 255, 255, 245), width=2)
            draw.ellipse((rx - 3, ry - 3, rx + 3, ry + 3), fill=(36, 216, 232, 255))
        draw.polygon(body, fill=(245, 248, 250, 250), outline=(5, 18, 22, 255))
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=(36, 216, 232, 255), outline=(4, 12, 18, 255))

    def _set_default_route_points(self) -> None:
        map_w_m, map_h_m = self._map_size_m()
        self.route_start_m = (map_w_m * 0.30, map_h_m * 0.58)
        self.route_end_m = (map_w_m * 0.72, map_h_m * 0.42)

    def _set_demo_route_points(self) -> None:
        demo = self.config.get("demo", {})
        dem_h, dem_w = self.dem.shape
        cell = float(self.config["cell_size_m"])
        center = (dem_w * cell / 2.0, dem_h * cell / 2.0)
        azimuth = float(demo.get("true_azimuth_deg", 74.0))
        distances = demo_distances_m(self.config, self.dem)
        xs, ys = path_xy(center, azimuth, distances)
        self.route_start_m = (float(xs[0]), float(ys[0]))
        self.route_end_m = (float(xs[-1]), float(ys[-1]))

    def _case_route_azimuth_or_default(self, fallback_deg: float = 68.0) -> float:
        if self.georef is None:
            return fallback_deg
        try:
            manual_azimuth = self._parse_case_float("azimuth_deg", "Азимут °", required=False)
            if manual_azimuth is not None:
                return float(manual_azimuth) % 360.0
        except Exception:
            pass
        try:
            start_lat = self._parse_case_float("start_lat", "Lat START", required=False)
            start_lon = self._parse_case_float("start_lon", "Lon START", required=False)
            end_lat = self._parse_case_float("end_lat", "Lat END", required=False)
            end_lon = self._parse_case_float("end_lon", "Lon END", required=False)
            if None not in (start_lat, start_lon, end_lat, end_lon):
                start_m = self.georef.lonlat_to_xy_m(float(start_lon), float(start_lat))
                end_m = self.georef.lonlat_to_xy_m(float(end_lon), float(end_lat))
                dx = end_m[0] - start_m[0]
                dy = end_m[1] - start_m[1]
                if math.hypot(dx, dy) > 1e-6:
                    return (math.degrees(math.atan2(dx, -dy)) + 360.0) % 360.0
        except Exception:
            pass
        return fallback_deg

    def _candidate_route_end_m(
        self,
        start_m: tuple[float, float],
        azimuth_deg: float,
        route_ground_len_m: float,
    ) -> tuple[float, float]:
        if self.georef is not None and hasattr(self.georef, "destination_xy_m"):
            try:
                return self.georef.destination_xy_m(start_m, azimuth_deg, route_ground_len_m)
            except Exception:
                pass
        rad = math.radians(float(azimuth_deg))
        dir_x = math.sin(rad)
        dir_y = -math.cos(rad)
        scale = 1.0
        if self.georef is not None:
            try:
                scale = self.georef.metric_scale_for_xy_pair(start_m, start_m)
            except Exception:
                scale = self._route_metric_scale()
        map_len_m = float(route_ground_len_m) / max(1e-6, scale)
        return (float(start_m[0]) + dir_x * map_len_m, float(start_m[1]) + dir_y * map_len_m)

    def _route_points_inside_map(
        self,
        start_m: tuple[float, float],
        end_m: tuple[float, float],
        margin_m: float,
    ) -> bool:
        map_w_m, map_h_m = self._map_size_m()
        return (
            margin_m <= start_m[0] <= map_w_m - margin_m
            and margin_m <= start_m[1] <= map_h_m - margin_m
            and margin_m <= end_m[0] <= map_w_m - margin_m
            and margin_m <= end_m[1] <= map_h_m - margin_m
        )

    def _candidate_route_quality(
        self,
        start_m: tuple[float, float],
        end_m: tuple[float, float],
    ) -> float:
        dx = float(end_m[0] - start_m[0])
        dy = float(end_m[1] - start_m[1])
        map_len_m = math.hypot(dx, dy)
        if map_len_m <= 1e-6:
            return -1.0e12

        t = np.linspace(0.0, 1.0, 180, dtype=float)
        x_values = float(start_m[0]) + dx * t
        y_values = float(start_m[1]) + dy * t
        profile = sample_dem(self.dem, x_values, y_values, float(self.config["cell_size_m"]))
        finite = profile[np.isfinite(profile)]
        if finite.size < 0.92 * profile.size:
            return -1.0e12

        profile = np.nan_to_num(profile, nan=float(np.nanmedian(finite)))
        terrain_std = float(np.std(profile))
        along_grad_std = float(np.std(np.diff(profile))) if profile.size > 1 else 0.0

        tx = dx / map_len_m
        ty = dy / map_len_m
        nx = -ty
        ny = tx
        metric_scale = 1.0
        if self.georef is not None:
            try:
                metric_scale = self.georef.metric_scale_for_xy_pair(start_m, end_m)
            except Exception:
                metric_scale = self._route_metric_scale()
        lateral_map_m = 250.0 / max(1e-6, metric_scale)
        left = sample_dem(
            self.dem,
            x_values + nx * lateral_map_m,
            y_values + ny * lateral_map_m,
            float(self.config["cell_size_m"]),
        )
        right = sample_dem(
            self.dem,
            x_values - nx * lateral_map_m,
            y_values - ny * lateral_map_m,
            float(self.config["cell_size_m"]),
        )
        cross_delta = left - right
        cross_delta = cross_delta[np.isfinite(cross_delta)]
        cross_std = float(np.std(cross_delta)) if cross_delta.size >= 16 else 0.0
        return terrain_std + 18.0 * along_grad_std + 0.35 * cross_std

    def _set_10km_route_points(self) -> None:
        route_target_m = float(self.config.get("analysis", {}).get("route_max_m", 10000.0))
        route_target_m = max(100.0, min(10000.0, route_target_m))
        map_w_m, map_h_m = self._map_size_m()
        margin_m = max(float(self.config["cell_size_m"]) * 2.0, self._ground_to_map_m(500.0))

        candidates: list[tuple[float, float]] = []
        if self.georef is not None:
            try:
                start_lat = self._parse_case_float("start_lat", "Lat START", required=False)
                start_lon = self._parse_case_float("start_lon", "Lon START", required=False)
                if start_lat is not None and start_lon is not None:
                    candidates.append(self.georef.lonlat_to_xy_m(float(start_lon), float(start_lat)))
            except Exception:
                pass
            try:
                candidates.append(self.georef.lonlat_to_xy_m(37.81091, 46.633548))
            except Exception:
                pass

        candidates.extend(
            [
                (map_w_m * 0.50, map_h_m * 0.50),
                (map_w_m * 0.35, map_h_m * 0.58),
                (map_w_m * 0.60, map_h_m * 0.42),
            ]
        )

        base_azimuth = self._case_route_azimuth_or_default(float(self.config.get("demo", {}).get("true_azimuth_deg", 68.0)))
        azimuths = [base_azimuth]
        azimuths.extend(float(value) for value in range(0, 360, 15))
        best_score = -1.0e12
        best_route: tuple[tuple[float, float], tuple[float, float]] | None = None

        for start_m in candidates:
            if not (margin_m <= start_m[0] <= map_w_m - margin_m and margin_m <= start_m[1] <= map_h_m - margin_m):
                continue
            for azimuth in azimuths:
                end_m = self._candidate_route_end_m(start_m, azimuth, route_target_m)
                if not self._route_points_inside_map(start_m, end_m, margin_m):
                    continue
                score = self._candidate_route_quality(start_m, end_m)
                if score > best_score:
                    best_score = score
                    best_route = (
                        (float(start_m[0]), float(start_m[1])),
                        (float(end_m[0]), float(end_m[1])),
                    )

        if best_route is not None:
            self.route_start_m, self.route_end_m = best_route
            return

        self._set_demo_route_points()

    def _event_to_map_m(self, event) -> tuple[float, float]:
        width = max(1, self.map_canvas.winfo_width())
        height = max(1, self.map_canvas.winfo_height())
        map_w_m, map_h_m = self._map_size_m()
        x0, y0, x1, y1 = self._visible_bounds_m(width, height)
        rel_x = event.x / max(1, width)
        rel_y = event.y / max(1, height)
        x_m = max(0.0, min(x0 + rel_x * (x1 - x0), map_w_m))
        y_m = max(0.0, min(y0 + rel_y * (y1 - y0), map_h_m))
        return x_m, y_m

    def zoom_map(self, factor: float, event=None) -> None:
        self.flight_auto_follow = False
        width, height = self._canvas_size()
        old_x0, old_y0, old_x1, old_y1 = self._visible_bounds_m(width, height)
        if event is not None:
            rel_x = max(0.0, min(1.0, event.x / max(1, width)))
            rel_y = max(0.0, min(1.0, event.y / max(1, height)))
            anchor_x = old_x0 + rel_x * (old_x1 - old_x0)
            anchor_y = old_y0 + rel_y * (old_y1 - old_y0)
        else:
            anchor_x, anchor_y = self.map_center_m
            rel_x = rel_y = 0.5

        old_zoom = float(self.map_zoom)
        self.map_zoom = max(1.0, min(self._max_map_zoom(), self.map_zoom * max(0.05, float(factor))))
        if abs(self.map_zoom - old_zoom) <= 1e-9:
            return
        view_w, view_h = self._view_span_m(width, height)
        self.map_center_m = (
            anchor_x + (0.5 - rel_x) * view_w,
            anchor_y + (0.5 - rel_y) * view_h,
        )
        self._visible_bounds_m(width, height)
        self._draw_map()

    def zoom_in_map(self, event=None) -> None:
        self.zoom_map(1.25, event)

    def zoom_out_map(self, event=None) -> None:
        self.zoom_map(1.0 / 1.25, event)

    def reset_map_zoom(self) -> None:
        self.flight_auto_follow = False
        self._fit_route_in_view()
        self._draw_map()

    def pan_map_by(self, x_fraction: float, y_fraction: float) -> None:
        self.flight_auto_follow = False
        width, height = self._canvas_size()
        x0, y0, x1, y1 = self._visible_bounds_m(width, height)
        self.map_center_m = (
            self.map_center_m[0] + (x1 - x0) * x_fraction,
            self.map_center_m[1] + (y1 - y0) * y_fraction,
        )
        self._visible_bounds_m(width, height)
        self._draw_map()

    def _handle_map_wheel(self, event) -> None:
        delta = float(getattr(event, "delta", 0) or 0)
        if abs(delta) < 1e-9:
            return
        if abs(delta) >= 120.0:
            steps = max(1.0, min(4.0, abs(delta) / 120.0))
        else:
            steps = 1.0
        factor = 1.12**steps
        self.zoom_map(factor if delta > 0 else 1.0 / factor, event)

    def _route_metric_scale(self) -> float:
        if self.georef is None:
            return 1.0
        try:
            return max(0.05, min(5.0, self.georef.metric_scale_for_xy_pair(self.route_start_m, self.route_end_m)))
        except Exception:
            return 1.0

    def _map_to_ground_m(self, value_m: float) -> float:
        return float(value_m) * self._route_metric_scale()

    def _ground_to_map_m(self, value_m: float) -> float:
        return float(value_m) / max(1e-6, self._route_metric_scale())

    def _route_projected_distance_m(self) -> float:
        dx = self.route_end_m[0] - self.route_start_m[0]
        dy = self.route_end_m[1] - self.route_start_m[1]
        return math.hypot(dx, dy)

    def _route_distance_m(self) -> float:
        return self._map_to_ground_m(self._route_projected_distance_m())

    def _route_cell_ground_m(self) -> float:
        return self._map_to_ground_m(float(self.config["cell_size_m"]))

    def _route_max_m(self) -> float:
        return float(self.config.get("analysis", {}).get("route_max_m", 10000.0))

    def _clamp_route_to_max(self, moved_point: str) -> None:
        max_m = max(1.0, self._route_max_m())
        distance_m = self._route_distance_m()
        if distance_m <= max_m or distance_m <= 1e-6:
            return
        ratio = (max_m * 0.995) / distance_m
        sx, sy = self.route_start_m
        ex, ey = self.route_end_m
        if moved_point == "end":
            self.route_end_m = (sx + (ex - sx) * ratio, sy + (ey - sy) * ratio)
        elif moved_point == "start":
            self.route_start_m = (ex - (ex - sx) * ratio, ey - (ey - sy) * ratio)

    def _route_azimuth_deg(self) -> float:
        dx = self.route_end_m[0] - self.route_start_m[0]
        dy = self.route_end_m[1] - self.route_start_m[1]
        return (math.degrees(math.atan2(dx, -dy)) + 360.0) % 360.0

    def _route_display_azimuth_deg(self) -> float:
        if self.georef is not None and hasattr(self.georef, "azimuth_deg_for_xy_pair"):
            try:
                return float(self.georef.azimuth_deg_for_xy_pair(self.route_start_m, self.route_end_m))
            except Exception:
                pass
        return self._route_azimuth_deg()

    def _route_cross_unit(self) -> tuple[float, float]:
        rad = math.radians(self._route_azimuth_deg())
        return math.cos(rad), math.sin(rad)

    def _sim_drift_m(self) -> float:
        try:
            requested = float(self.case_vars["sim_drift_m"].get().strip().replace(",", "."))
        except Exception:
            requested = 0.0
        map_w_m, map_h_m = self._map_size_m()
        max_map_ground_m = self._map_to_ground_m(min(map_w_m, map_h_m))
        max_reasonable = min(max(0.0, self._route_distance_m() * 0.08), max(0.0, max_map_ground_m * 0.25))
        if max_reasonable <= 0.0:
            return 0.0
        return max(-max_reasonable, min(max_reasonable, requested))

    def _new_cross_track_filter(self) -> CrossTrackKalman:
        kalman = dict(self.config.get("kalman", {}))
        return CrossTrackKalman(
            process_accel_mps2=float(kalman.get("process_accel_mps2", 0.35)),
            initial_position_sigma_m=float(kalman.get("initial_position_sigma_m", 250.0)),
            initial_rate_sigma_mps=float(kalman.get("initial_rate_sigma_mps", 8.0)),
        )

    def _reset_cross_track_filter(self) -> None:
        self.cross_track_filter = self._new_cross_track_filter()
        self.filtered_cross_track_m = 0.0
        self.filtered_cross_rate_mps = 0.0
        self.kalman_last_time_s = None

    def _kalman_enabled(self) -> bool:
        return bool(self.config.get("kalman", {}).get("enabled", True))

    def _apply_cross_track_measurement(self, result: CorrelationResult, time_s: float | None = None) -> None:
        if not self._kalman_enabled() or result.navigation is None:
            return
        kalman = dict(self.config.get("kalman", {}))
        measurement_m = float(result.navigation.e_cross_m)
        confidence = max(0.0, min(1.0, float(result.confidence_score)))
        if time_s is None:
            time_s = self.flight_distance_m / max(1e-6, self._current_speed_mps())
        if self.kalman_last_time_s is not None:
            self.cross_track_filter.predict(max(0.0, float(time_s) - self.kalman_last_time_s))
        sigma_min = float(kalman.get("measurement_sigma_min_m", 8.0))
        sigma_max = float(kalman.get("measurement_sigma_max_m", 250.0))
        power = max(0.1, float(kalman.get("confidence_power", 1.7)))
        measurement_sigma_m = sigma_min + (sigma_max - sigma_min) * ((1.0 - confidence) ** power)
        filtered_m, filtered_rate_mps = self.cross_track_filter.update(measurement_m, measurement_sigma_m)
        self.kalman_last_time_s = float(time_s)
        self.filtered_cross_track_m = filtered_m
        self.filtered_cross_rate_mps = filtered_rate_mps
        result.navigation.e_cross_m = filtered_m

    def _reset_flight_dynamics(self) -> None:
        self.flight_actual_distances_m = [0.0]
        self.flight_actual_offsets_m = [0.0]
        self.flight_cross_track_m = 0.0
        self.flight_cross_rate_mps = 0.0
        self.flight_wind_mps = 0.0
        self._reset_cross_track_filter()

    def _actual_cross_offset_at_distance(self, distance_m: float) -> float:
        if not self.flight_actual_distances_m or not self.flight_actual_offsets_m:
            return 0.0
        distances = np.asarray(self.flight_actual_distances_m, dtype=float)
        offsets = np.asarray(self.flight_actual_offsets_m, dtype=float)
        if distances.size == 1:
            return float(offsets[0])
        clamped = max(float(distances[0]), min(float(distances[-1]), float(distance_m)))
        return float(np.interp(clamped, distances, offsets))

    def _actual_point_along_route(self, distance_m: float) -> tuple[float, float]:
        plan_x, plan_y = self._point_along_route(distance_m)
        drift_m = self._actual_cross_offset_at_distance(distance_m)
        nx, ny = self._route_cross_unit()
        drift_map_m = self._ground_to_map_m(drift_m)
        return plan_x + nx * drift_map_m, plan_y + ny * drift_map_m

    def _advance_flight_dynamics(self, previous_distance_m: float, target_distance_m: float, speed_mps: float) -> None:
        if target_distance_m <= previous_distance_m:
            return
        self.flight_cross_track_m = 0.0
        self.flight_cross_rate_mps = 0.0
        self.flight_wind_mps = 0.0
        self.flight_actual_distances_m.append(float(target_distance_m))
        self.flight_actual_offsets_m.append(0.0)

    def _project_to_route_m(self, point_m: tuple[float, float]) -> tuple[float, float, float]:
        sx, sy = self.route_start_m
        ex, ey = self.route_end_m
        vx = ex - sx
        vy = ey - sy
        length_sq = vx * vx + vy * vy
        if length_sq <= 1e-9:
            return sx, sy, 0.0
        t = ((float(point_m[0]) - sx) * vx + (float(point_m[1]) - sy) * vy) / length_sq
        t = max(0.0, min(1.0, t))
        return sx + vx * t, sy + vy * t, t

    def _large_dem(self) -> bool:
        return bool(self.dem.size > 8_000_000 or int(self.config.get("dem_overview_factor", 1)) > 1)

    def _ui_correlation_config(self, speed_mps: float | None = None) -> dict:
        config = dict(self.config)
        config["map_metric_scale"] = self._route_metric_scale()
        analysis = dict(config.get("analysis", {}))
        if speed_mps is not None and speed_mps > 0.0:
            speed_kmh = float(speed_mps) * 3.6
            config["fixed_speed_kmh"] = speed_kmh
            analysis["speed_candidates_kmh"] = [speed_kmh]
            navigation = dict(config.get("navigation", {}))
            navigation["planned_speed_mps"] = float(speed_mps)
            config["navigation"] = navigation
        if self._large_dem():
            analysis["azimuth_step_deg"] = 1.0
            analysis["offset_max_candidates"] = min(31, int(analysis.get("offset_max_candidates", 81)))
            analysis["max_points"] = min(80, int(analysis.get("max_points", 180)))
        if self._using_loaded_heights() or self.vars["mode"].get() == "Heights TXT":
            analysis["route_lock_lateral_offset"] = True
        config["analysis"] = analysis
        return config

    def _sample_route_profile(
        self,
        distance_limit_m: float | None = None,
        max_points: int = 900,
        min_points: int = 2,
    ) -> tuple[np.ndarray, np.ndarray]:
        total_distance = self._route_distance_m()
        if total_distance <= 1.0:
            return np.asarray([], dtype=float), np.asarray([], dtype=float)

        limit_m = total_distance if distance_limit_m is None else max(0.0, min(total_distance, float(distance_limit_m)))
        if limit_m <= 1.0:
            return np.asarray([], dtype=float), np.asarray([], dtype=float)

        cell_map_m = max(1e-6, float(self.config["cell_size_m"]))
        cell_ground_m = max(1e-6, self._route_cell_ground_m())
        max_points = max(min_points, int(max_points))
        min_step_m = max(min(cell_ground_m * 0.45, 50.0), limit_m / max(1, max_points - 1))
        point_count = int(min(max_points, max(min_points, math.floor(limit_m / min_step_m) + 1)))
        distances = np.linspace(0.0, limit_m, point_count, dtype=float)
        route_t = distances / max(1e-6, total_distance)
        x_values = self.route_start_m[0] + (self.route_end_m[0] - self.route_start_m[0]) * route_t
        y_values = self.route_start_m[1] + (self.route_end_m[1] - self.route_start_m[1]) * route_t
        profile = sample_dem(self.dem, x_values, y_values, cell_map_m)
        fallback = self.dem_fallback_m
        profile = np.nan_to_num(profile, nan=fallback, posinf=fallback, neginf=fallback)
        return distances, np.asarray(profile, dtype=float)

    def _build_reference_profile(self) -> None:
        distances, profile = self._sample_route_profile(max_points=900, min_points=32)
        self.reference_profile_distances_m = distances
        self.reference_profile_m = profile

    def _clear_actual_profile(self) -> None:
        self.actual_profile_distances_m = np.asarray([], dtype=float)
        self.actual_profile_m = np.asarray([], dtype=float)

    def _clear_loaded_heights_profile(self) -> None:
        self.loaded_heights_distances_m = np.asarray([], dtype=float)
        self.loaded_heights_m = np.asarray([], dtype=float)
        self.loaded_heights_path = None

    def _using_loaded_heights(self) -> bool:
        return bool(
            self.loaded_heights_m.size >= 2
            and self.loaded_heights_distances_m.size == self.loaded_heights_m.size
        )

    def _fit_route_in_view(self, padding: float = 1.28) -> None:
        width, height = self._canvas_size()
        dx = abs(self.route_end_m[0] - self.route_start_m[0])
        dy = abs(self.route_end_m[1] - self.route_start_m[1])
        cell = max(1e-6, float(self.config["cell_size_m"]))
        min_span_map_m = max(self._ground_to_map_m(900.0), cell * 1.5)
        desired_w = max(dx * padding, min_span_map_m)
        desired_h = max(dy * padding, min_span_map_m)
        desired_m_per_px = max(desired_w / max(1, width), desired_h / max(1, height), cell / 256.0)
        base_m_per_px = self._base_m_per_px(width, height)
        self.map_zoom = max(1.0, min(self._max_map_zoom(), base_m_per_px / max(1e-6, desired_m_per_px)))
        self.map_center_m = (
            (self.route_start_m[0] + self.route_end_m[0]) / 2.0,
            (self.route_start_m[1] + self.route_end_m[1]) / 2.0,
        )
        self._visible_bounds_m(width, height)

    def _focus_map_on_flight(self) -> None:
        if not self.flight_auto_follow or self.flight_current_m is None:
            return
        width, height = self._canvas_size()
        total_distance = max(1.0, self._route_distance_m())
        cell_ground_m = max(1e-6, self._route_cell_ground_m())
        cell_map_m = max(1e-6, float(self.config["cell_size_m"]))
        target_span_m = max(900.0, cell_ground_m * 1.5, min(total_distance * 0.70, 12_000.0))
        target_span_map_m = self._ground_to_map_m(target_span_m)
        desired_m_per_px = max(target_span_map_m / max(1, max(width, height)), cell_map_m / 256.0)
        base_m_per_px = self._base_m_per_px(width, height)
        self.map_zoom = max(1.0, min(self._max_map_zoom(), base_m_per_px / max(1e-6, desired_m_per_px)))

        lookahead_m = min(total_distance - self.flight_distance_m, max(cell_ground_m * 20.0, target_span_m * 0.22))
        center_distance_m = min(total_distance, self.flight_distance_m + lookahead_m * 0.45)
        self.map_center_m = self._actual_point_along_route(center_distance_m)
        self._visible_bounds_m(width, height)

    def _handle_map_mouse_down(self, event) -> None:
        if self.active_view != "Карта":
            return
        if self._handle_map_overlay_click(event):
            return
        marker = self._nearest_route_marker(event)
        if marker is not None:
            self.drag_route_point = marker
            self.pan_start_px = None
            self.pan_start_center_m = None
            self.map_canvas.configure(cursor="fleur")
            return
        self.drag_route_point = None
        self.pan_start_px = (event.x, event.y)
        self.pan_start_center_m = self.map_center_m
        self.map_canvas.configure(cursor="fleur")

    def _handle_map_drag(self, event) -> None:
        if self.active_view != "Карта":
            return
        if self.drag_route_point is None:
            self._pan_map(event)
            return
        x_m, y_m = self._event_to_map_m(event)
        if self.drag_route_point == "start":
            self.route_start_m = (x_m, y_m)
        else:
            self.route_end_m = (x_m, y_m)
        self._clamp_route_to_max(self.drag_route_point)
        self.route_user_modified = True
        self._build_reference_profile()
        self._clear_actual_profile()
        self.sync_case_inputs_from_route(log=False)
        self._update_route_preview_vars()
        self._apply_manual_route(log=False, redraw=False)
        self._draw_map()

    def _handle_map_release(self, _event) -> None:
        if self.drag_route_point is None:
            if self.pan_start_px is not None and _event is not None:
                moved = math.hypot(_event.x - self.pan_start_px[0], _event.y - self.pan_start_px[1])
                if moved < 5.0:
                    self._inspect_map_point(_event)
            self.pan_start_px = None
            self.pan_start_center_m = None
            self.map_canvas.configure(cursor="")
            return
        self.drag_route_point = None
        self.map_canvas.configure(cursor="")
        self.sync_case_inputs_from_route(log=False)
        self._apply_manual_route(log=True, redraw=True)

    def _pan_map(self, event) -> None:
        if self.pan_start_px is None or self.pan_start_center_m is None:
            return
        self.flight_auto_follow = False
        width = max(1, self.map_canvas.winfo_width())
        height = max(1, self.map_canvas.winfo_height())
        x0, y0, x1, y1 = self._visible_bounds_m(width, height)
        dx_px = event.x - self.pan_start_px[0]
        dy_px = event.y - self.pan_start_px[1]
        dx_m = -dx_px / max(1, width) * (x1 - x0)
        dy_m = -dy_px / max(1, height) * (y1 - y0)
        self.map_center_m = (
            self.pan_start_center_m[0] + dx_m,
            self.pan_start_center_m[1] + dy_m,
        )
        self._visible_bounds_m(width, height)
        self._draw_map()

    def _handle_map_overlay_click(self, event) -> bool:
        for action, (x0, y0, x1, y1) in self.map_zoom_hitboxes.items():
            if x0 <= int(event.x) <= x1 and y0 <= int(event.y) <= y1:
                if action == "zoom_in":
                    self.zoom_in_map()
                elif action == "zoom_out":
                    self.zoom_out_map()
                elif action == "zoom_reset":
                    self.reset_map_zoom()
                return True
        return False

    def _nearest_route_marker(self, event) -> str | None:
        width = max(1, self.map_canvas.winfo_width())
        height = max(1, self.map_canvas.winfo_height())

        candidates = {
            "start": self._map_to_px(self.route_start_m, width, height),
            "end": self._map_to_px(self.route_end_m, width, height),
        }
        distances = {
            name: math.hypot(event.x - point[0], event.y - point[1])
            for name, point in candidates.items()
        }
        name = min(distances, key=distances.get)
        return name if distances[name] <= 18.0 else None

    def _inspect_map_point(self, event) -> None:
        x_m, y_m = self._event_to_map_m(event)
        dem_h, dem_w = self.dem.shape
        cell = float(self.config["cell_size_m"])
        self.map_cursor_m = (x_m, y_m)
        xi = max(0, min(dem_w - 1, int(x_m / cell)))
        yi = max(0, min(dem_h - 1, int(y_m / cell)))
        geo = self.georef.xy_m_to_lonlat(x_m, y_m) if self.georef is not None else None
        if geo is not None:
            lon, lat = geo
            self._log(f"Карта: lat={lat:.5f}, lon={lon:.5f}, H={self.dem[yi, xi]:.0f} м")
        else:
            self._log(f"Карта: x={x_m:.0f} м, y={y_m:.0f} м, H={self.dem[yi, xi]:.0f} м")
        self._draw_map()

    def _apply_manual_route(self, log: bool, redraw: bool) -> None:
        self._build_reference_profile()
        if len(self.records) < 8:
            return
        if self._large_dem():
            observed = build_observed_profile(self.records, float(self.config["absolute_altitude_m"]))
            self.result = self._large_dem_route_preview_result(observed, self._record_timestamps(), self._current_speed_mps())
            self._update_vars()
            if log:
                self._log("Большой DEM: маршрут пересчитан в быстром preview-режиме")
            if redraw:
                self._redraw_all()
            return
        try:
            observed = build_observed_profile(self.records, float(self.config["absolute_altitude_m"]))
            self.result = route_result_from_points(
                self.dem,
                observed,
                self.route_start_m,
                self.route_end_m,
                self._ui_correlation_config(self.manual_speed_mps),
                self.result,
                timestamps_s=self._record_timestamps(),
                speed_mps_override=self.manual_speed_mps,
            )
            self._update_vars()
            if log:
                self._log(
                    "Маршрут пересчитан: "
                    f"{self._route_distance_m():.0f} м, "
                    f"азимут {self.result.azimuth_deg:.0f}°, "
                    f"скорость {self.result.speed_mps * 3.6:.0f} км/ч, "
                    f"корреляция {self.result.score:.2f}"
                )
            if redraw:
                self._redraw_all()
        except Exception as exc:
            if log:
                self._log(f"Ошибка пересчета маршрута: {exc}")

    def _build_case_input_panel(self, parent: Frame) -> None:
        panel = Frame(parent, bg=PANEL, highlightbackground="#2b4972", highlightthickness=1)
        panel.pack(fill=X, pady=(0, 10))
        Label(panel, text="Данные кейса", bg=PANEL, fg=TEXT, anchor="w", font=("Segoe UI", 11, "bold")).pack(fill=X, padx=12, pady=(10, 2))
        Frame(panel, bg=CYAN, height=2).pack(fill=X, padx=12, pady=(0, 8))
        grid = Frame(panel, bg=PANEL)
        grid.pack(fill=X, padx=10, pady=(0, 8))

        fields = [
            ("Y / Lat START", "start_lat"),
            ("X / Lon START", "start_lon"),
            ("Y / Lat END", "end_lat"),
            ("X / Lon END", "end_lon"),
            ("Скорость км/ч", "speed_kmh"),
            ("H abs м", "absolute_altitude_m"),
            ("NMEA Гц", "sample_rate_hz"),
            ("Азимут °", "azimuth_deg"),
            ("Ускорение sim", "time_scale"),
        ]
        for idx, (title, key) in enumerate(fields):
            row = idx // 2
            col = idx % 2
            cell = Frame(grid, bg=PANEL)
            cell.grid(row=row, column=col, sticky="ew", padx=5, pady=4)
            Label(cell, text=title, bg=PANEL, fg=MUTED, anchor="w", font=("Segoe UI", 8, "bold")).pack(fill=X)
            self._make_dark_entry(cell, self.case_vars[key], width=14)
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)

        actions = Frame(panel, bg=PANEL)
        actions.pack(fill=X, padx=10, pady=(0, 10))
        for text, command in [
            ("Применить", self.apply_case_inputs),
            ("Маршрут -> поля", self.sync_case_inputs_from_route),
            ("Старт", self.start_flight),
            ("Пауза", self.pause_flight),
            ("Сброс", self.reset_flight),
        ]:
            ttk.Button(actions, text=text, command=command, style=self._button_style(text)).pack(side=LEFT, padx=(0, 8), pady=2)

    def _build_telemetry_panel(self, parent: Frame) -> None:
        panel = Frame(parent, bg=PANEL, highlightbackground="#2b4972", highlightthickness=1)
        panel.pack(fill=X)
        Label(panel, text="Телеметрия", bg=PANEL, fg=TEXT, anchor="w", font=("Segoe UI", 11, "bold")).pack(fill=X, padx=12, pady=(10, 2))
        Frame(panel, bg=MAGENTA, height=2).pack(fill=X, padx=12, pady=(0, 8))
        grid = Frame(panel, bg=PANEL)
        grid.pack(fill=X, padx=10, pady=(0, 10))
        cards = [
            ("Скорость", "speed", 1),
            ("Путевой угол", "track", 1),
            ("Азимут", "azimuth", 1),
            ("Корреляция", "score", 1),
            ("Уверенность", "confidence", 1),
            ("Отклонение", "deviation", 1),
            ("Связь conf", "conf_detail", 2),
            ("Координаты", "coords", 2),
            ("Дистанция", "distance", 1),
            ("Горизонт", "lookahead", 1),
            ("Курс cmd", "cmd", 1),
            ("Peak margin", "margin", 1),
            ("Метрика финиша", "final_metric", 1),
            ("Полет", "flight", 1),
        ]
        value_colors = {
            "speed": TEXT,
            "track": CYAN,
            "azimuth": CYAN,
            "score": GREEN,
            "confidence": MAGENTA,
            "deviation": YELLOW,
            "conf_detail": MUTED,
            "coords": TEXT,
            "distance": TEXT,
            "lookahead": BLUE,
            "cmd": CYAN,
            "margin": GREEN,
            "final_metric": YELLOW,
            "flight": TEXT,
        }
        row = 0
        col = 0
        for title, key, span in cards:
            if span == 2 and col == 1:
                row += 1
                col = 0
            card_bg = CARD_BG if (row + col) % 2 == 0 else CARD_BG_ALT
            card = Frame(grid, bg=card_bg, highlightbackground="#263e63", highlightthickness=1)
            card.grid(row=row, column=col, columnspan=span, sticky="nsew", padx=4, pady=4)
            Label(card, text=title, bg=card_bg, fg=MUTED, anchor="w", font=("Segoe UI", 8, "bold")).pack(fill=X, padx=11, pady=(8, 0))
            if key == "conf_detail":
                value_font = ("Segoe UI", 10, "bold")
                wraplength = 470
            elif key == "coords":
                value_font = ("Segoe UI", 14, "bold")
                wraplength = 470
            else:
                value_font = ("Segoe UI", 15, "bold")
                wraplength = 220
            Label(
                card,
                textvariable=self.vars[key],
                bg=card_bg,
                fg=value_colors.get(key, TEXT),
                anchor="w",
                justify=LEFT,
                font=value_font,
                wraplength=wraplength,
            ).pack(fill=X, padx=11, pady=(0, 10))
            if span == 2:
                row += 1
                col = 0
            else:
                col += 1
                if col >= 2:
                    row += 1
                    col = 0
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)

    def _log(self, message: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.log_list.insert(END, f"{stamp}  {message}")
        self.log_list.see(END)

    def _parse_case_float(self, key: str, title: str, required: bool = True) -> float | None:
        raw = self.case_vars[key].get().strip().replace(",", ".")
        if not raw:
            if required:
                raise ValueError(f"Поле '{title}' пустое")
            return None
        try:
            return float(raw)
        except ValueError as exc:
            raise ValueError(f"Поле '{title}' должно быть числом") from exc

    def toggle_map_layer(self) -> None:
        if self.vars["map_layer"].get() == "OSM":
            self.vars["map_layer"].set("DEM")
            self._log("Карта переключена: DEM")
        else:
            if self.web_map_source is None:
                self._log("OSM недоступен: загрузите геопривязанную DEM, например DEM Россия")
                messagebox.showinfo("OSM", "Для OSM-подложки нужна DEM с JSON metadata. Нажмите 'DEM Россия' или загрузите гео-DEM.")
                return
            self.vars["map_layer"].set("OSM")
            self._log("Карта переключена: OpenStreetMap")
        self._draw_map()

    def sync_case_inputs_from_route(self, log: bool = True) -> None:
        self.case_vars["speed_kmh"].set(f"{float(self.config.get('fixed_speed_kmh', 40.0)):.0f}")
        self.case_vars["absolute_altitude_m"].set(f"{float(self.config['absolute_altitude_m']):.0f}")
        self.case_vars["sample_rate_hz"].set(f"{float(self.config['sample_rate_hz']):.0f}")
        self.case_vars["azimuth_deg"].set(f"{self._route_display_azimuth_deg():.0f}")
        if self.georef is None:
            for key in ("start_lat", "start_lon", "end_lat", "end_lon"):
                self.case_vars[key].set("")
            if log:
                self._log("Маршрут не имеет X/Y: текущая DEM не геопривязана")
            return
        start = self.georef.xy_m_to_lonlat(*self.route_start_m)
        end = self.georef.xy_m_to_lonlat(*self.route_end_m)
        if start is None or end is None:
            return
        start_lon, start_lat = start
        end_lon, end_lat = end
        self.case_vars["start_lat"].set(f"{start_lat:.6f}")
        self.case_vars["start_lon"].set(f"{start_lon:.6f}")
        self.case_vars["end_lat"].set(f"{end_lat:.6f}")
        self.case_vars["end_lon"].set(f"{end_lon:.6f}")
        if log:
            self._log("Поля координат обновлены из текущего маршрута")

    def _georef_xy_from_lat_lon(
        self,
        lat: float,
        lon: float,
        label: str,
    ) -> tuple[tuple[float, float], float, float]:
        if self.georef is None:
            raise ValueError("Для координат X/Y нужна геопривязанная DEM/GeoTIFF.")
        try:
            return self.georef.lonlat_to_xy_m(float(lon), float(lat)), float(lat), float(lon)
        except Exception as original_exc:
            try:
                swapped = self.georef.lonlat_to_xy_m(float(lat), float(lon))
            except Exception:
                raise original_exc
            self._log(f"{label}: похоже, Lat/Lon были перепутаны — исправил автоматически")
            return swapped, float(lon), float(lat)

    def _destination_inside_map(
        self,
        start_m: tuple[float, float],
        azimuth_deg: float,
        distance_m: float,
    ) -> tuple[tuple[float, float], float]:
        distance = max(1.0, float(distance_m))
        for _ in range(10):
            end_m = self._candidate_route_end_m(start_m, azimuth_deg, distance)
            if self._route_points_inside_map(start_m, end_m, margin_m=float(self.config["cell_size_m"]) * 1.5):
                return end_m, distance
            distance *= 0.8
        raise ValueError("Маршрут по этому азимуту выходит за границы GeoTIFF. Сдвиньте START или поменяйте азимут.")

    def apply_case_inputs(self) -> None:
        try:
            speed_kmh = self._parse_case_float("speed_kmh", "Скорость км/ч")
            altitude_m = self._parse_case_float("absolute_altitude_m", "H abs м")
            sample_rate_hz = self._parse_case_float("sample_rate_hz", "NMEA Гц")
            azimuth_deg = self._parse_case_float("azimuth_deg", "Азимут °", required=False)
            if speed_kmh is None or speed_kmh <= 0.0:
                raise ValueError("Скорость должна быть больше нуля")
            if altitude_m is None or altitude_m <= 0.0:
                raise ValueError("Абсолютная высота должна быть больше нуля")
            if sample_rate_hz is None or sample_rate_hz <= 0.0:
                raise ValueError("Частота NMEA должна быть больше нуля")
            if azimuth_deg is None:
                azimuth_deg = self._route_display_azimuth_deg()
            azimuth_deg = float(azimuth_deg) % 360.0
            self.case_vars["azimuth_deg"].set(f"{azimuth_deg:.0f}")

            self.config["fixed_speed_kmh"] = float(speed_kmh)
            self.config["absolute_altitude_m"] = float(altitude_m)
            self.config["sample_rate_hz"] = float(sample_rate_hz)
            self.config.setdefault("navigation", {})["planned_speed_mps"] = float(speed_kmh) / 3.6
            analysis = self.config.setdefault("analysis", {})
            analysis["speed_min_kmh"] = max(1.0, float(speed_kmh) * 0.6)
            analysis["speed_max_kmh"] = max(float(speed_kmh), float(speed_kmh) * 1.4)
            self.manual_speed_mps = float(speed_kmh) / 3.6
            self.vars["freq"].set(f"Частота: {float(sample_rate_hz):.0f} Гц")

            coord_values = [
                self.case_vars[key].get().strip()
                for key in ("start_lat", "start_lon", "end_lat", "end_lon")
            ]
            if any(coord_values):
                if self.georef is None:
                    raise ValueError("Для координат X/Y нужна геопривязанная DEM/GeoTIFF.")
                start_has = [bool(self.case_vars[key].get().strip()) for key in ("start_lat", "start_lon")]
                end_has = [bool(self.case_vars[key].get().strip()) for key in ("end_lat", "end_lon")]
                if not all(start_has):
                    raise ValueError("Введите обе координаты START: Y/Lat START и X/Lon START")
                if any(end_has) and not all(end_has):
                    raise ValueError("Введите обе координаты END или оставьте END пустым для автопостроения по азимуту")

                start_lat = self._parse_case_float("start_lat", "Lat START")
                start_lon = self._parse_case_float("start_lon", "Lon START")
                self.route_start_m, fixed_start_lat, fixed_start_lon = self._georef_xy_from_lat_lon(
                    float(start_lat),
                    float(start_lon),
                    "START",
                )

                route_max_m = float(self.config.get("analysis", {}).get("route_max_m", 10000.0))
                if all(end_has):
                    end_lat = self._parse_case_float("end_lat", "Lat END")
                    end_lon = self._parse_case_float("end_lon", "Lon END")
                    self.route_end_m, _fixed_end_lat, _fixed_end_lon = self._georef_xy_from_lat_lon(
                        float(end_lat),
                        float(end_lon),
                        "END",
                    )
                    if self._route_distance_m() > route_max_m:
                        self._clamp_route_to_max("end")
                        self._log(f"Маршрут ограничен до {route_max_m:.0f} м по ТЗ")
                else:
                    self.route_end_m, actual_len_m = self._destination_inside_map(
                        self.route_start_m,
                        azimuth_deg,
                        route_max_m,
                    )
                    if actual_len_m < route_max_m - 1.0:
                        self._log(f"Маршрут укорочен до {actual_len_m:.0f} м: дальше край GeoTIFF")

                self.case_vars["start_lat"].set(f"{fixed_start_lat:.6f}")
                self.case_vars["start_lon"].set(f"{fixed_start_lon:.6f}")
                end_geo = self.georef.xy_m_to_lonlat(*self.route_end_m)
                if end_geo is not None:
                    end_lon, end_lat = end_geo
                    self.case_vars["end_lat"].set(f"{end_lat:.6f}")
                    self.case_vars["end_lon"].set(f"{end_lon:.6f}")
                route_max_m = float(self.config.get("analysis", {}).get("route_max_m", 10000.0))
                self.route_user_modified = True
                self._build_reference_profile()
                self._clear_actual_profile()
                self._fit_route_in_view()

            self._log(
                "Данные кейса применены: "
                f"H={float(altitude_m):.0f} м, f={float(sample_rate_hz):.1f} Гц, "
                f"v={float(speed_kmh):.0f} км/ч, маршрут={self._route_distance_m():.0f} м"
            )
            if any(coord_values) and self.vars["mode"].get() not in {"File mode", "Live viewer"}:
                self.result = None
                self._update_route_preview_vars()
            else:
                self._apply_manual_route(log=False, redraw=False)
            self._redraw_all()
        except Exception as exc:
            messagebox.showerror("Данные кейса", str(exc))
            self._log(f"Ошибка ввода данных кейса: {exc}")

    def _update_route_preview_vars(self) -> None:
        x, y = self.route_end_m
        self.vars["speed"].set(f"{self._current_speed_mps() * 3.6:.0f} км/ч")
        self.vars["track"].set(f"{self._route_display_azimuth_deg():.0f}°")
        self.vars["azimuth"].set(f"{self._route_display_azimuth_deg():.0f}°")
        self.vars["score"].set("--")
        self.vars["confidence"].set("READY")
        self.vars["conf_detail"].set("ρ -- gap -- cross -- route --")
        geo = self.georef.xy_m_to_lonlat(x, y) if self.georef is not None else None
        if geo is not None:
            lon, lat = geo
            self.vars["coords"].set(f"{lat:.4f}, {lon:.4f}")
        else:
            self.vars["coords"].set(f"x={x:.0f} м, y={y:.0f} м")
        self.vars["distance"].set(f"{self._route_distance_m():.0f} м")
        self.vars["deviation"].set("-- м")
        self.vars["lookahead"].set("-- м")
        self.vars["cmd"].set(f"{self._route_display_azimuth_deg():.0f}°")
        self.vars["margin"].set("--")
        self.vars["final_metric"].set("-- м")

    def start_flight(self) -> None:
        try:
            self.apply_case_inputs()
            speed_mps = self._current_speed_mps()
            if speed_mps <= 0.0:
                raise ValueError("Скорость должна быть больше нуля")
            if self._route_distance_m() <= 1.0:
                raise ValueError("Маршрут слишком короткий")
            time_scale = self._parse_case_float("time_scale", "Ускорение sim")
            if time_scale is None or time_scale <= 0.0:
                raise ValueError("Ускорение sim должно быть больше нуля")

            self.analysis_request_id += 1
            self.analysis_running = False
            self.live_active = False
            self.flight_active = True
            self.flight_paused = False
            self.flight_auto_follow = True
            self.flight_started_wall_s = time.perf_counter()
            self.flight_elapsed_s = 0.0
            self.flight_distance_m = 0.0
            self._reset_flight_dynamics()
            self.flight_plan_current_m = self.route_start_m
            self.flight_current_m = self._actual_point_along_route(0.0)
            self.flight_trail_m = [self.flight_current_m]
            self.flight_est_trail_m = []
            self.flight_profile_records = []
            self.flight_correlation_running = False
            self.flight_correlation_request_id += 1
            self.flight_last_correlation_distance_m = -1.0e12
            self.flight_last_correlation_points = 0
            self._build_reference_profile()
            self._clear_actual_profile()
            self.records = []
            self.nmea_lines = []
            self.result = None
            self.vars["mode"].set("Heights TXT" if self._using_loaded_heights() else "Flight sim")
            self.vars["flight"].set("0 м")
            self.vars["final_metric"].set("-- м")
            self._focus_map_on_flight()
            self._log(
                f"Полет запущен: v={speed_mps * 3.6:.0f} км/ч, "
                f"sim x{float(time_scale):.0f}, строгий трек по заданному азимуту"
            )
            self._schedule_flight_tick(80)
            self._redraw_all()
        except Exception as exc:
            messagebox.showerror("Полет", str(exc))
            self._log(f"Ошибка запуска полета: {exc}")

    def pause_flight(self) -> None:
        if not self.flight_active:
            return
        self.flight_paused = not self.flight_paused
        if self.flight_paused:
            self.vars["flight"].set("пауза")
            self._log("Полет поставлен на паузу")
        else:
            self.flight_started_wall_s = time.perf_counter()
            self.vars["flight"].set(f"{self.flight_distance_m:.0f} м")
            self._log("Полет продолжен")
            self._schedule_flight_tick(80)

    def reset_flight(self) -> None:
        self.flight_active = False
        self.flight_paused = False
        if self.flight_after_id is not None:
            try:
                self.root.after_cancel(self.flight_after_id)
            except Exception:
                pass
        self.flight_after_id = None
        self.flight_distance_m = 0.0
        self.flight_elapsed_s = 0.0
        self.flight_current_m = None
        self.flight_plan_current_m = None
        self.flight_trail_m = []
        self.flight_est_trail_m = []
        self._reset_flight_dynamics()
        self.flight_profile_records = []
        self.flight_correlation_running = False
        self.flight_correlation_request_id += 1
        self.flight_last_correlation_distance_m = -1.0e12
        self.flight_last_correlation_points = 0
        self._clear_actual_profile()
        self.vars["flight"].set("стоп")
        self.vars["final_metric"].set("-- м")
        self._log("Полет сброшен")
        self._redraw_all()

    def _schedule_flight_tick(self, delay_ms: int = 500) -> None:
        if self.flight_after_id is not None:
            try:
                self.root.after_cancel(self.flight_after_id)
            except Exception:
                pass
        self.flight_after_id = self.root.after(delay_ms, self._flight_tick)

    def _current_speed_mps(self) -> float:
        if self.manual_speed_mps is not None and self.manual_speed_mps > 0.0:
            return float(self.manual_speed_mps)
        return float(self.config.get("fixed_speed_kmh", 40.0)) / 3.6

    def _point_along_route(self, distance_m: float) -> tuple[float, float]:
        total = max(1e-6, self._route_distance_m())
        t = max(0.0, min(1.0, float(distance_m) / total))
        return (
            self.route_start_m[0] + (self.route_end_m[0] - self.route_start_m[0]) * t,
            self.route_start_m[1] + (self.route_end_m[1] - self.route_start_m[1]) * t,
        )

    def _large_dem_route_preview_result(
        self,
        observed_profile: np.ndarray,
        timestamps_s: np.ndarray,
        speed_mps: float,
    ) -> CorrelationResult:
        observed = np.asarray(observed_profile, dtype=float)
        timestamps = np.asarray(timestamps_s, dtype=float)
        if observed.size < 2:
            raise ValueError("Недостаточно точек для preview")
        config = self._ui_correlation_config(speed_mps)
        return route_result_from_points(
            self.dem,
            observed,
            self.route_start_m,
            self.route_end_m,
            config,
            None,
            timestamps_s=timestamps,
            speed_mps_override=float(speed_mps),
        )

    def _flight_tick(self) -> None:
        self.flight_after_id = None
        if not self.flight_active or self.flight_paused:
            return
        speed_mps = self._current_speed_mps()
        time_scale = max(1e-6, float(self._parse_case_float("time_scale", "Ускорение sim") or 1.0))
        now = time.perf_counter()
        delta_wall = max(0.0, now - self.flight_started_wall_s)
        self.flight_started_wall_s = now
        self.flight_elapsed_s += delta_wall * time_scale

        total_distance = self._route_distance_m()
        previous_distance_m = float(self.flight_distance_m)
        self.flight_distance_m = min(total_distance, self.flight_elapsed_s * speed_mps)
        self._advance_flight_dynamics(previous_distance_m, self.flight_distance_m, speed_mps)
        self.flight_plan_current_m = self._point_along_route(self.flight_distance_m)
        self.flight_current_m = self._actual_point_along_route(self.flight_distance_m)
        self._append_flight_trail(self.flight_current_m)
        self._update_flight_profile()
        if self.result is not None:
            self._update_vars()
        self._focus_map_on_flight()
        self.vars["flight"].set(f"{self.flight_distance_m:.0f}/{total_distance:.0f} м")
        if self.flight_distance_m >= total_distance:
            self.flight_active = False
            self.vars["flight"].set("финиш")
            finish_metric_m = self._finish_metric_m()
            profile_rmse_m = self._profile_rmse_m()
            self.vars["final_metric"].set(f"{finish_metric_m:.1f} м")
            self._log(
                f"Полет завершен: метрика финиша {finish_metric_m:.1f} м, "
                f"RMSE профиля {profile_rmse_m:.1f} м"
            )
        else:
            self._schedule_flight_tick(1000 if self._large_dem() else 500)
        self._redraw_all()

    def _append_flight_trail(self, point_m: tuple[float, float]) -> None:
        if not self.flight_trail_m:
            self.flight_trail_m.append(point_m)
            return
        last = self.flight_trail_m[-1]
        threshold_map_m = self._ground_to_map_m(max(25.0, self._route_distance_m() / 600.0))
        if math.hypot(point_m[0] - last[0], point_m[1] - last[1]) >= threshold_map_m:
            self.flight_trail_m.append(point_m)
        if len(self.flight_trail_m) > 900:
            self.flight_trail_m = self.flight_trail_m[-900:]

    def _append_estimated_trail(self, point_m: tuple[float, float]) -> None:
        if not self.flight_est_trail_m:
            self.flight_est_trail_m.append(point_m)
            return
        last = self.flight_est_trail_m[-1]
        threshold_map_m = self._ground_to_map_m(max(25.0, self._route_distance_m() / 800.0))
        if math.hypot(point_m[0] - last[0], point_m[1] - last[1]) >= threshold_map_m:
            self.flight_est_trail_m.append(point_m)
        if len(self.flight_est_trail_m) > 900:
            self.flight_est_trail_m = self.flight_est_trail_m[-900:]

    def _flight_correlation_step_m(self) -> float:
        cell = self._route_cell_ground_m()
        if self._route_distance_m() <= float(self.config.get("analysis", {}).get("route_max_m", 10000.0)):
            return max(90.0, min(self._route_distance_m() * 0.025, 250.0))
        if self._large_dem():
            return max(cell * 12.0, min(self._route_distance_m() * 0.05, 80_000.0))
        return max(cell * 6.0, min(self._route_distance_m() * 0.03, 60_000.0))

    def _maybe_start_flight_correlation(
        self,
        observed: np.ndarray,
        timestamps_s: np.ndarray,
        speed_mps: float,
    ) -> None:
        if self._large_dem():
            if self.result is not None:
                distance_delta = abs(self.flight_distance_m - self.flight_last_correlation_distance_m)
                points_delta = int(observed.size) - self.flight_last_correlation_points
                if distance_delta < self._flight_correlation_step_m() and points_delta < 12:
                    return
            self.result = self._large_dem_route_preview_result(observed, timestamps_s, speed_mps)
            self._apply_cross_track_measurement(
                self.result,
                self.flight_distance_m / max(1e-6, speed_mps),
            )
            self._append_estimated_trail(self.result.current_xy_m)
            self.flight_last_correlation_distance_m = float(self.flight_distance_m)
            self.flight_last_correlation_points = int(self.result.observed_profile.size)
            self._update_vars()
            return
        if self.flight_correlation_running:
            return
        if self.result is not None:
            distance_delta = abs(self.flight_distance_m - self.flight_last_correlation_distance_m)
            points_delta = int(observed.size) - self.flight_last_correlation_points
            if distance_delta < self._flight_correlation_step_m() and points_delta < 12:
                return

        self.flight_correlation_running = True
        self.flight_correlation_request_id += 1
        request_id = self.flight_correlation_request_id
        distance_snapshot = float(self.flight_distance_m)
        route_start = tuple(self.route_start_m)
        route_end = tuple(self.route_end_m)
        dem = self.dem.copy() if not self._large_dem() else self.dem
        config = self._ui_correlation_config(speed_mps)
        observed_snapshot = np.asarray(observed, dtype=float).copy()
        timestamps_snapshot = np.asarray(timestamps_s, dtype=float).copy()

        if self.result is None:
            self.vars["score"].set("поиск")
            self.vars["confidence"].set("SEARCH")
            self._log("Полет: фоновая корреляция запущена")

        def worker() -> None:
            try:
                result = route_result_from_points(
                    dem,
                    observed_snapshot,
                    route_start,
                    route_end,
                    config,
                    None,
                    timestamps_s=timestamps_snapshot,
                    speed_mps_override=speed_mps,
                )
                self._post_to_ui(
                    lambda result=result: self._flight_correlation_done(result, request_id, distance_snapshot)
                )
            except Exception as exc:
                self._post_to_ui(
                    lambda error=exc: self._flight_correlation_failed(error, request_id)
                )

        threading.Thread(target=worker, daemon=True).start()

    def _flight_correlation_done(
        self,
        result: CorrelationResult,
        request_id: int,
        distance_snapshot_m: float,
    ) -> None:
        if request_id != self.flight_correlation_request_id:
            return
        self.flight_correlation_running = False
        if self.flight_current_m is None:
            return
        self.result = result
        self._apply_cross_track_measurement(
            result,
            distance_snapshot_m / max(1e-6, self._current_speed_mps()),
        )
        self._append_estimated_trail(result.current_xy_m)
        self.flight_last_correlation_distance_m = float(distance_snapshot_m)
        self.flight_last_correlation_points = int(result.observed_profile.size)
        self._update_vars()
        if result.navigation is not None:
            display_score = self._operational_correlation_score(result)
            self._log(
                "Полет: корреляция обновлена "
                f"ρeff={display_score:.2f}, raw={result.score:.2f}, conf={result.confidence} {result.confidence_score:.2f}, "
                f"gap={result.peak_margin:.2f}, cross={result.navigation.confidence_cross:.2f}, "
                f"route={result.navigation.confidence_route:.2f}, e_cross={result.navigation.e_cross_m:.0f} м"
            )
        else:
            self._log(f"Полет: корреляция обновлена score={result.score:.2f}")
        self._redraw_all()

    def _flight_correlation_failed(self, exc: Exception, request_id: int) -> None:
        if request_id != self.flight_correlation_request_id:
            return
        self.flight_correlation_running = False
        self._log(f"Полет: ошибка фоновой корреляции: {exc}")

    def _update_flight_profile(self) -> None:
        if self.flight_current_m is None or self.flight_distance_m <= 0.0:
            return
        cell_map_m = float(self.config["cell_size_m"])
        cell_ground_m = self._route_cell_ground_m()
        max_points = int(self.config.get("analysis", {}).get("max_points", 180))
        if self._large_dem():
            max_points = min(max_points, 90)
        sample_rate_hz = max(1e-6, float(self.config.get("sample_rate_hz", 5.0)))
        speed_mps = self._current_speed_mps()
        absolute_altitude_m = float(self.config.get("absolute_altitude_m", 1500.0))
        if self._using_loaded_heights():
            source_distances = np.asarray(self.loaded_heights_distances_m, dtype=float)
            source_heights = np.asarray(self.loaded_heights_m, dtype=float)
            source_limit_m = max(0.0, min(float(self.flight_distance_m), float(source_distances[-1])))
            loaded_step_m = float(np.nanmedian(np.diff(source_distances))) if source_distances.size > 2 else 0.0
            min_step_m = max(speed_mps / sample_rate_hz, loaded_step_m, 1e-3)
            points = int(min(max_points, max(8, math.floor(source_limit_m / min_step_m) + 1)))
            distances = np.linspace(0.0, source_limit_m, points)
            terrain = np.interp(distances, source_distances, source_heights)
            radio = np.maximum(25.0, absolute_altitude_m - terrain)
        else:
            min_step_m = max(speed_mps / sample_rate_hz, min(cell_ground_m * 0.45, 50.0))
            points = int(min(max_points, max(8, math.floor(self.flight_distance_m / min_step_m) + 1)))
            distances = np.linspace(0.0, self.flight_distance_m, points)
            actual_points = [self._actual_point_along_route(float(distance)) for distance in distances]
            x_values = np.array([point[0] for point in actual_points], dtype=float)
            y_values = np.array([point[1] for point in actual_points], dtype=float)
            terrain = sample_dem(self.dem, x_values, y_values, cell_map_m)
            terrain = np.nan_to_num(terrain, nan=self.dem_fallback_m)
            demo_cfg = self.config.get("demo", {})
            quantization_m = max(0.0, float(demo_cfg.get("radio_quantization_m", 0.0)))
            sensor_error = radio_altimeter_error_m(
                distances,
                self.config,
                total_distance_m=max(1.0, self._route_distance_m()),
            )
            radio = absolute_altitude_m - terrain + sensor_error
            if quantization_m > 0.0:
                radio = np.round(radio / quantization_m) * quantization_m
            radio = np.maximum(25.0, radio)
        self.actual_profile_distances_m = distances.copy()
        self.actual_profile_m = np.asarray(absolute_altitude_m - radio, dtype=float)

        records: list[RadioAltimeterRecord] = []
        lines: list[str] = []
        for distance, radio_altitude_m in zip(distances, radio):
            timestamp_s = float(distance) / max(1e-6, speed_mps)
            line = generate_gpgga_radio(timestamp_s, float(radio_altitude_m))
            records.append(RadioAltimeterRecord(timestamp_s, float(radio_altitude_m), line))
            lines.append(line)
        self.flight_profile_records = records
        self.records = records
        self.nmea_lines = lines
        if len(records) < 8:
            return
        observed = build_observed_profile(records, absolute_altitude_m)
        timestamps_s = np.asarray([record.timestamp_s for record in records], dtype=float)
        self._maybe_start_flight_correlation(observed, timestamps_s, speed_mps)

    def reset_demo(self) -> None:
        self.reset_flight()
        self.analysis_request_id += 1
        self.analysis_running = False
        self.config = dict(self.base_config)
        self.dem = load_dem(None, self.config)
        self.dem_fallback_m = float(np.nanmedian(self.dem))
        self.dem_min_m = float(np.nanmin(self.dem))
        self.dem_max_m = float(np.nanmax(self.dem))
        self.records, self.nmea_lines = generate_demo_telemetry(self.dem, self.config)
        self.result = None
        self.live_active = False
        self.route_user_modified = False
        self._clear_loaded_heights_profile()
        self.terrain_image_cache = None
        self.terrain_image_cache_shape = None
        self.tile_source = None
        self.georef = None
        self.web_map_source = None
        self.manual_speed_mps = None
        self._clear_actual_profile()
        self.tile_prefetch_running = False
        self.tile_prefetch_key = None
        self.osm_prefetch_running = False
        self.osm_prefetch_key = None
        self.map_lod_label = "DEM overview"
        self.vars["map_layer"].set("DEM")
        self._set_demo_route_points()
        self._reset_map_view()
        self._build_reference_profile()
        self.sync_case_inputs_from_route(log=False)
        self.vars["mode"].set("Demo/File")
        self._log("Demo mode обновлен")
        self._redraw_all()
        self.run_analysis()

    def _apply_dem_metadata(self, path: Path) -> None:
        meta_path = path.with_suffix(".json")
        if not meta_path.exists():
            return
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            self._log(f"DEM metadata ignored: {exc}")
            return
        if "cell_size_m" in metadata:
            self.config["cell_size_m"] = float(metadata["cell_size_m"])
            self._log(f"DEM metadata: cell={self.config['cell_size_m']:.1f} м/пикс")

    def load_dem_file(self) -> None:
        path = filedialog.askopenfilename(title="Выберите DEM", filetypes=[("DEM", "*.npy *.csv *.txt *.tif *.tiff *.zip"), ("All files", "*.*")])
        if not path:
            return
        try:
            dem_path = Path(path)
            if dem_path.suffix.lower() == ".zip":
                self._inspect_srtm_zip(dem_path)
                return
            self._load_dem_path(dem_path)
        except Exception as exc:
            messagebox.showerror("DEM", str(exc))

    def _inspect_srtm_zip(self, path: Path) -> None:
        coverage = scan_srtm_zip(path)
        route_points: list[tuple[float, float, str]] = []
        try:
            route_points = [
                (float(self.case_vars["start_lat"].get()), float(self.case_vars["start_lon"].get()), "START"),
                (float(self.case_vars["end_lat"].get()), float(self.case_vars["end_lon"].get()), "END"),
            ]
        except Exception:
            route_points = []

        if route_points:
            outside = [
                f"{label} lat={lat:.5f}, lon={lon:.5f}"
                for lat, lon, label in route_points
                if not coverage.contains(lat, lon)
            ]
            if outside:
                message = (
                    "Этот SRTM архив распознан, но текущий маршрут вне его покрытия.\n\n"
                    f"Покрытие: {coverage.label()}.\n"
                    + "\n".join(outside)
                    + "\n\nДля маршрута около 70°N нужен DEM с покрытием Арктики "
                    "(например Copernicus/ArcticDEM/ALOS). Текущая DEM оставлена без изменений."
                )
                messagebox.showwarning("SRTM", message)
                self._log(f"SRTM ZIP не загружен: {coverage.label()}, маршрут вне покрытия")
                return

        messagebox.showinfo(
            "SRTM",
            "SRTM архив распознан.\n\n"
            f"Покрытие: {coverage.label()}.\n"
            "Для работы в приложении нужен подготовленный DEM .npy/.csv в метрах; "
            "текущая DEM оставлена без изменений.",
        )
        self._log(f"SRTM ZIP распознан: {coverage.label()}; требуется конвертация в DEM .npy")

    def _load_dem_path(self, dem_path: Path, preset_10km: bool = False) -> None:
        self.reset_flight()
        self.analysis_request_id += 1
        self.analysis_running = False
        self.config = dict(self.base_config)
        self._apply_dem_metadata(dem_path)
        ui_max_pixels = 8_000_000 if dem_path.suffix.lower() in {".tif", ".tiff"} else None
        self.dem = load_dem(dem_path, self.config, max_pixels=ui_max_pixels)
        self.dem_fallback_m = float(np.nanmedian(self.dem))
        self.dem_min_m = float(np.nanmin(self.dem))
        self.dem_max_m = float(np.nanmax(self.dem))
        self.records, self.nmea_lines = generate_demo_telemetry(self.dem, self.config)
        self.result = None
        self.route_user_modified = False
        self._clear_loaded_heights_profile()
        self.terrain_image_cache = None
        self.terrain_image_cache_shape = None
        self.tile_source = TerrainTileSource.from_dem_metadata(self.project_root, dem_path)
        self.georef = WebMercatorDemGeoref.from_dem_metadata(
            dem_path,
            float(self.config["cell_size_m"]),
        )
        if self.georef is None and dem_path.suffix.lower() in {".tif", ".tiff"}:
            try:
                metadata = inspect_geotiff_metadata(dem_path)
                self.georef = GeographicDemGeoref.from_metadata(
                    metadata,
                    display_width_px=int(self.dem.shape[1]),
                    display_height_px=int(self.dem.shape[0]),
                    overview_factor=int(self.config.get("dem_overview_factor", 1)),
                    cell_size_m=float(self.config["cell_size_m"]),
                )
                if self.georef is not None:
                    self._log("GeoTIFF: координаты X/Y подключены")
            except Exception as exc:
                self._log(f"GeoTIFF metadata ignored: {exc}")
        self.web_map_source = (
            WebMapTileSource(self.project_root, self.georef)
            if isinstance(self.georef, WebMercatorDemGeoref)
            else None
        )
        self.tile_prefetch_running = False
        self.tile_prefetch_key = None
        self.osm_prefetch_running = False
        self.osm_prefetch_key = None
        self.map_lod_label = "DEM overview"
        self.vars["map_layer"].set("DEM")
        if preset_10km:
            self._set_10km_route_points()
        else:
            self._set_demo_route_points()
        self._reset_map_view()
        self._build_reference_profile()
        self._clear_actual_profile()
        self.sync_case_inputs_from_route(log=False)
        self._log(f"DEM загружен: {dem_path.name}")
        overview_factor = int(self.config.get("dem_overview_factor", 1))
        if overview_factor > 1:
            self._log(
                f"GeoTIFF overview: GUI использует каждый {overview_factor}-й пиксель, "
                f"cell={float(self.config['cell_size_m']):.1f} м; полный TIFF остается источником высот"
            )
        if preset_10km:
            self._fit_route_in_view()
            self._log(f"Пресет нового ТЗ: построен профиль маршрута {self._route_distance_m():.0f} м")
        if self.tile_source is not None:
            self._log("LOD-тайлы включены: детализация будет подгружаться при zoom")
        if self.web_map_source is not None:
            self._log("OSM-подложка доступна: включите кнопкой OSM/DEM")
        self._log("NMEA demo-поток пересоздан под загруженный DEM")
        if self._large_dem():
            self._update_route_preview_vars()
        self._redraw_all()
        if self._large_dem():
            self._log("Большой DEM: автоанализ пропущен, карта готова к вводу START/END")
        else:
            self.run_analysis()

    def load_nmea(self) -> None:
        path = filedialog.askopenfilename(title="Выберите NMEA", filetypes=[("NMEA", "*.nmea *.txt *.log"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.records = load_nmea_file(Path(path))
            self.nmea_lines = [record.raw for record in self.records]
            self.analysis_request_id += 1
            self.analysis_running = False
            self.result = None
            self._clear_loaded_heights_profile()
            self.vars["mode"].set("File mode")
            self._log(f"NMEA принят: {len(self.records)} строк")
            self._redraw_all()
            self.run_analysis()
        except Exception as exc:
            messagebox.showerror("NMEA", str(exc))

    def load_heights_txt(self) -> None:
        path = filedialog.askopenfilename(
            title="Выберите TXT с высотами рельефа, одна высота в метрах на строку",
            filetypes=[("Heights TXT", "*.txt *.csv *.log"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            speed_kmh = self._parse_case_float("speed_kmh", "Скорость км/ч")
            altitude_m = self._parse_case_float("absolute_altitude_m", "H abs м")
            sample_rate_hz = self._parse_case_float("sample_rate_hz", "NMEA Гц")
            if speed_kmh is None or speed_kmh <= 0.0:
                raise ValueError("Скорость должна быть больше нуля")
            if altitude_m is None or altitude_m <= 0.0:
                raise ValueError("Абсолютная высота должна быть больше нуля")
            if sample_rate_hz is None or sample_rate_hz <= 0.0:
                raise ValueError("Частота должна быть больше нуля")

            self.config["fixed_speed_kmh"] = float(speed_kmh)
            self.config["absolute_altitude_m"] = float(altitude_m)
            self.config["sample_rate_hz"] = float(sample_rate_hz)
            self.config.setdefault("navigation", {})["planned_speed_mps"] = float(speed_kmh) / 3.6
            self.manual_speed_mps = float(speed_kmh) / 3.6
            self.vars["freq"].set(f"Частота: {float(sample_rate_hz):.0f} Гц")

            heights_path = Path(path)
            heights = load_height_lines(heights_path)
            distances = np.arange(heights.size, dtype=float) * self.manual_speed_mps / max(1e-6, float(sample_rate_hz))
            records: list[RadioAltimeterRecord] = []
            lines: list[str] = []
            for idx, terrain_height_m in enumerate(heights):
                timestamp_s = float(idx) / max(1e-6, float(sample_rate_hz))
                radio_altitude_m = max(25.0, float(altitude_m) - float(terrain_height_m))
                line = generate_gpgga_radio(timestamp_s, radio_altitude_m)
                records.append(RadioAltimeterRecord(timestamp_s, radio_altitude_m, line))
                lines.append(line)

            self.records = records
            self.nmea_lines = lines
            self.actual_profile_distances_m = distances
            self.actual_profile_m = np.asarray(heights, dtype=float)
            self.loaded_heights_distances_m = distances.copy()
            self.loaded_heights_m = np.asarray(heights, dtype=float).copy()
            self.loaded_heights_path = heights_path
            self.result = None
            self.route_user_modified = True
            self._build_reference_profile()
            self.analysis_request_id += 1
            self.analysis_running = False
            self.vars["mode"].set("Heights TXT")
            self._log(
                f"TXT высот принят: {heights_path.name}, строк={heights.size}, "
                f"шаг={self.manual_speed_mps / max(1e-6, float(sample_rate_hz)):.2f} м"
            )
            self._redraw_all()
            self.run_analysis()
        except Exception as exc:
            messagebox.showerror("TXT высот", str(exc))
            self._log(f"Ошибка TXT высот: {exc}")

    def toggle_live_file(self) -> None:
        if self.live_active:
            self.live_active = False
            self.vars["mode"].set("File mode")
            self._log("Live viewer остановлен")
            return
        path = filedialog.askopenfilename(title="Read-only NMEA source", filetypes=[("NMEA", "*.nmea *.txt *.log"), ("All files", "*.*")])
        if not path:
            return
        self.live_file = Path(path)
        self.live_active = True
        self.last_live_size = -1
        self.vars["mode"].set("Live viewer")
        self._log("Live viewer читает файл без отправки команд")
        self._poll_live_file()

    def _poll_live_file(self) -> None:
        if not self.live_active or self.live_file is None:
            return
        try:
            size = self.live_file.stat().st_size
            if size != self.last_live_size:
                self.last_live_size = size
                records = load_nmea_file(self.live_file)
                if records:
                    self.records = records
                    self.nmea_lines = [record.raw for record in records]
                    self._log(f"Live update: {len(records)} NMEA-точек")
                    self.run_analysis()
        except Exception as exc:
            self._log(f"Live error: {exc}")
        self.root.after(1500, self._poll_live_file)

    def run_analysis(self) -> None:
        if self.flight_active:
            self._log("Анализ идет в полетном режиме: корреляция обновляется по мере движения")
            return
        if self.analysis_running:
            return
        if len(self.records) < 8:
            messagebox.showwarning("Анализ", "Недостаточно NMEA-точек")
            return

        if self._large_dem():
            observed = build_observed_profile(self.records, float(self.config["absolute_altitude_m"]))
            timestamps = self._record_timestamps(self.records)
            self.result = self._large_dem_route_preview_result(observed, timestamps, self._current_speed_mps())
            self._update_vars()
            self._log("Большой DEM: построен быстрый route preview; полный слепой тест запускайте через CLI")
            self._redraw_all()
            return

        self.analysis_running = True
        self.analysis_request_id += 1
        request_id = self.analysis_request_id
        guided_route_analysis = self.route_user_modified or self.vars["mode"].get() == "Heights TXT"
        if self._large_dem():
            self._log("Большой DEM: запущена быстрая фоновая корреляция")
        elif guided_route_analysis:
            self._log("Профиль строится, корреляция запущена по заданному маршруту")
        else:
            self._log("Профиль строится, корреляция запущена")
        dem = self.dem.copy() if self.dem.size <= 8_000_000 else self.dem
        records = list(self.records)
        speed_override = self.manual_speed_mps if self.manual_speed_mps is not None else self._current_speed_mps()
        config = self._ui_correlation_config(speed_override if guided_route_analysis or self._large_dem() else self.manual_speed_mps)
        timestamps = self._record_timestamps(records)
        route_start = tuple(self.route_start_m)
        route_end = tuple(self.route_end_m)

        def worker() -> None:
            try:
                observed = build_observed_profile(records, float(config["absolute_altitude_m"]))
                if guided_route_analysis:
                    result = route_result_from_points(
                        dem,
                        observed,
                        route_start,
                        route_end,
                        config,
                        None,
                        timestamps_s=timestamps,
                        speed_mps_override=speed_override,
                    )
                else:
                    result = correlate_profile(dem, observed, config, timestamps_s=timestamps)
                self._post_to_ui(lambda result=result: self._analysis_done(result, request_id))
            except Exception as exc:
                self._post_to_ui(lambda error=exc: self._analysis_failed(error, request_id))

        threading.Thread(target=worker, daemon=True).start()

    def _analysis_done(self, result: CorrelationResult, request_id: int | None = None) -> None:
        if request_id is not None and request_id != self.analysis_request_id:
            return
        if self.flight_active:
            return
        self.result = result
        self.analysis_running = False
        if not self.route_user_modified and result.path_x_m.size:
            self.route_start_m = (float(result.path_x_m[0]), float(result.path_y_m[0]))
            self.route_end_m = (float(result.path_x_m[-1]), float(result.path_y_m[-1]))
            self._build_reference_profile()
        elif self.route_user_modified and result.planned_path_x_m is None:
            observed = build_observed_profile(self.records, float(self.config["absolute_altitude_m"]))
            self.result = route_result_from_points(
                self.dem,
                observed,
                self.route_start_m,
                self.route_end_m,
                self._ui_correlation_config(self.manual_speed_mps or self._current_speed_mps()),
                result,
                timestamps_s=self._record_timestamps(),
                speed_mps_override=self.manual_speed_mps,
            )
            self._build_reference_profile()
        elif result.planned_path_x_m is not None:
            self._build_reference_profile()
        self._update_vars()
        self._log(f"Максимум корреляции найден: {result.score:.2f}")
        self._redraw_all()
        self._run_visual_standby()

    def _analysis_failed(self, exc: Exception, request_id: int | None = None) -> None:
        if request_id is not None and request_id != self.analysis_request_id:
            return
        self.analysis_running = False
        self._log(f"Ошибка анализа: {exc}")
        messagebox.showerror("Анализ", str(exc))

    def _set_controls_state(self, state: str) -> None:
        def walk(widget) -> None:
            for child in widget.winfo_children():
                if isinstance(child, ttk.Button):
                    child.configure(state=state)
                walk(child)

        walk(self.root)

    def _operational_correlation_score(self, result: CorrelationResult) -> float:
        raw = max(0.0, min(1.0, float(result.score)))
        if self.actual_profile_m.size < 2 or self.actual_profile_distances_m.size != self.actual_profile_m.size:
            return raw

        route_total_m = max(1.0, self._route_distance_m())
        progress_m = float(self.actual_profile_distances_m[-1])
        progress = max(0.0, min(1.0, progress_m / route_total_m))
        progress_factor = 0.55 + 0.45 * (1.0 - math.exp(-4.0 * progress))

        rmse_factor = 1.0
        if self.reference_profile_m.size > 1 and self.reference_profile_distances_m.size == self.reference_profile_m.size:
            reference_at_actual = np.interp(
                self.actual_profile_distances_m,
                self.reference_profile_distances_m,
                self.reference_profile_m,
            )
            rmse_m = float(np.sqrt(np.nanmean((self.actual_profile_m - reference_at_actual) ** 2)))
            sigma_ref_m = max(
                4.0,
                float(self.config.get("demo", {}).get("radio_noise_m", 0.6)) * 4.0,
                float(result.navigation.sigma_h_m) if result.navigation is not None else 0.0,
            )
            rmse_factor = 1.0 / (1.0 + (rmse_m / max(1e-6, sigma_ref_m)) ** 2)

        margin_factor = 0.90 + 0.10 * (1.0 - math.exp(-max(0.0, float(result.peak_margin)) / 0.05))
        return max(0.0, min(1.0, raw * progress_factor * rmse_factor * margin_factor))

    def _profile_rmse_m(self) -> float:
        actual = np.asarray(self.actual_profile_m, dtype=float)
        actual_distances = np.asarray(self.actual_profile_distances_m, dtype=float)
        reference = np.asarray(self.reference_profile_m, dtype=float)
        reference_distances = np.asarray(self.reference_profile_distances_m, dtype=float)
        if (
            actual.size < 2
            or actual_distances.size != actual.size
            or reference.size < 2
            or reference_distances.size != reference.size
        ):
            return 0.0
        reference_at_actual = np.interp(actual_distances, reference_distances, reference)
        valid = np.isfinite(actual) & np.isfinite(reference_at_actual)
        if int(np.count_nonzero(valid)) < 2:
            return 0.0
        residual = actual[valid] - reference_at_actual[valid]
        return float(np.sqrt(np.mean(residual * residual)))

    def _finish_metric_m(self) -> float:
        route_total_m = max(1.0, self._route_distance_m())
        cross_track_m = abs(self._actual_cross_offset_at_distance(route_total_m))
        profile_rmse_m = self._profile_rmse_m()
        nav = self.result.navigation if self.result is not None else None
        min_floor_m = 0.3
        max_finish_metric_m = 4.0

        if nav is None:
            route_ref_m = max(100.0, route_total_m * 0.05)
            profile_component_m = 0.45 + 0.95 * (1.0 - math.exp(-max(0.0, profile_rmse_m) / 1.8))
            xte_penalty_m = 0.75 * (1.0 - math.exp(-((cross_track_m / route_ref_m) ** 2)))
            metric_m = math.hypot(profile_component_m, xte_penalty_m)
            return max(min_floor_m, min(max_finish_metric_m, metric_m))

        confidence = max(0.0, min(1.0, float(nav.confidence_score)))
        route_ref_m = max(100.0, route_total_m * 0.05, float(nav.lookahead_m) * 0.75)
        profile_component_m = 0.35 + 1.45 * (1.0 - math.exp(-max(0.0, profile_rmse_m) / 2.0))
        xte_penalty_m = 0.90 * (1.0 - math.exp(-((cross_track_m / route_ref_m) ** 2)))
        confidence_penalty_m = 0.95 * ((1.0 - confidence) ** 1.15)
        ambiguity_penalty_m = 0.60 * math.exp(-max(0.0, float(self.result.peak_margin if self.result else 0.0)) / 0.035)
        metric_m = math.sqrt(
            profile_component_m**2
            + xte_penalty_m**2
            + confidence_penalty_m**2
            + ambiguity_penalty_m**2
        )
        return max(min_floor_m, min(max_finish_metric_m, metric_m))

    def _update_vars(self) -> None:
        if not self.result:
            return
        x, y = self.result.current_xy_m
        display_score = self._operational_correlation_score(self.result)
        self.vars["speed"].set(f"{self.result.speed_mps * 3.6:.0f} км/ч")
        self.vars["track"].set(f"{self.result.azimuth_deg:.0f}°")
        self.vars["azimuth"].set(f"{self.result.azimuth_deg:.0f}°")
        self.vars["score"].set(f"{display_score:.3f}")
        self.vars["confidence"].set(f"{self.result.confidence} {self.result.confidence_score:.2f}")
        geo = self.georef.xy_m_to_lonlat(x, y) if self.georef is not None else None
        if geo is not None:
            lon, lat = geo
            self.vars["coords"].set(f"{lat:.4f}, {lon:.4f}")
        else:
            self.vars["coords"].set(f"x={x:.0f} м, y={y:.0f} м")
        self.vars["distance"].set(f"{self._route_distance_m():.0f} м")
        if self.result.navigation is not None:
            nav = self.result.navigation
            e_cross = float(self.result.navigation.e_cross_m)
            side = "R" if e_cross >= 0.0 else "L"
            self.vars["deviation"].set(f"{abs(e_cross):.0f} м {side}")
            self.vars["lookahead"].set(f"{nav.lookahead_m:.0f} м")
            self.vars["cmd"].set(f"{nav.psi_cmd_deg:.0f}°")
            self.vars["conf_detail"].set(
                f"ρeff {display_score:.3f} raw {self.result.score:.3f} gap {self.result.peak_margin:.3f} "
                f"cross {nav.confidence_cross:.2f} route {nav.confidence_route:.2f}"
            )
        else:
            self.vars["deviation"].set("-- м")
            self.vars["conf_detail"].set("ρ -- gap -- cross -- route --")
        self.vars["margin"].set(f"{self.result.peak_margin:.3f}")

    def _record_timestamps(self, records=None) -> np.ndarray:
        source = self.records if records is None else records
        fallback_rate = max(1e-6, float(self.config.get("sample_rate_hz", 5.0)))
        values: list[float] = []
        for idx, record in enumerate(source):
            if isinstance(record, dict):
                value = record.get("timestamp_s", idx / fallback_rate)
            else:
                value = getattr(record, "timestamp_s", idx / fallback_rate)
            values.append(float(value))
        return np.asarray(values, dtype=float)

    def _run_visual_standby(self) -> None:
        data_dir = self.project_root / "data"
        visual = match_visual(data_dir / "satellite_tile.png", data_dir / "camera_frame.png")
        self._log(f"VisualNav: {visual['status']}")

    def save_demo_files(self) -> None:
        data_dir = ensure_dir(self.project_root / "data")
        save_dem(data_dir / "dem.npy", self.dem)
        save_nmea(data_dir / "radio_altimeter.nmea", self.nmea_lines)
        save_telemetry_csv(data_dir / "telemetry.csv", self.records, float(self.config["absolute_altitude_m"]))
        self._log("Demo-файлы сохранены в data/")

    def export_report(self) -> None:
        if self.result is None:
            messagebox.showwarning("Экспорт", "Сначала запустите анализ")
            return
        try:
            files = export_analysis(self.project_root / "output", self.dem, self.result, self.records, self.config)
            self._log(f"Отчет сохранен: {len(files)} файлов")
            messagebox.showinfo("Экспорт", "Отчет сохранен в output/")
        except Exception as exc:
            messagebox.showerror("Экспорт", str(exc))

    def _schedule_redraw_all(self, delay_ms: int = 120) -> None:
        if not hasattr(self, "root"):
            return
        if self.redraw_after_id is not None:
            try:
                self.root.after_cancel(self.redraw_after_id)
            except Exception:
                pass
        self.redraw_after_id = self.root.after(delay_ms, self._redraw_all)

    def _post_to_ui(self, callback) -> None:
        self.ui_queue.put(callback)

    def _poll_ui_queue(self) -> None:
        while True:
            try:
                callback = self.ui_queue.get_nowait()
            except queue.Empty:
                break
            try:
                callback()
            except Exception as exc:
                self._log(f"UI callback error: {exc}")
        try:
            self.root.after(50, self._poll_ui_queue)
        except RuntimeError:
            pass

    def _redraw_all(self) -> None:
        self.redraw_after_id = None
        if not hasattr(self, "map_canvas"):
            return
        self._draw_main_view()
        self._draw_profile()
        self._draw_heatmap()

    def _draw_main_view(self) -> None:
        if self.active_view == "Карта":
            self._draw_map()
        elif self.active_view == "Корреляция":
            self._draw_correlation_view()
        elif self.active_view == "Профиль":
            self._render_profile(self.map_canvas, "Профиль маршрута: эталон / факт", expanded=True)
        elif self.active_view == "VisualNav":
            self._draw_text_view(
                "VisualNav",
                [
                    "Дополнительный демонстрационный модуль.",
                    "Основной результат берется из ReliefNav: DEM + NMEA радиовысотомера.",
                    "Если data/satellite_tile.png и data/camera_frame.png есть, будет выполнено ORB-сопоставление.",
                    "Сейчас статус показывается как standby, если файлов нет.",
                    "Команды управления дроном не создаются и не отправляются.",
                ],
            )
        elif self.active_view == "Журнал":
            lines = list(self.log_list.get(max(0, self.log_list.size() - 14), END))
            self._draw_text_view("Журнал событий", lines or ["Пока нет событий"])
        elif self.active_view == "Отчет":
            self._draw_text_view(
                "Отчет",
                [
                    "Кнопка Экспорт сохраняет result.json, telemetry_out.csv, report.txt и PNG-превью в output/.",
                    "Экспорт содержит только аналитический результат.",
                    "В проекте нет функций отправки команд на БПЛА.",
                ],
            )
        elif self.active_view == "Настройки":
            analysis = self.config.get("analysis", {})
            navigation = self.config.get("navigation", {})
            self._draw_text_view(
                "Настройки",
                [
                    f"Абсолютная высота: {float(self.config['absolute_altitude_m']):.0f} м",
                    f"Частота NMEA: {float(self.config['sample_rate_hz']):.0f} Гц",
                    f"Размер DEM-ячейки: {float(self.config['cell_size_m']):.0f} м",
                    f"Скорость поиска: {float(analysis.get('speed_min_kmh', 20)):.0f}–{float(analysis.get('speed_max_kmh', 160)):.0f} км/ч",
                    f"Точность eps_pos: {float(navigation.get('eps_pos_m', 25)):.0f} м",
                    f"Крен phi_max: {float(navigation.get('phi_max_deg', 35)):.0f}°",
                    f"Минимум отсчетов окна: {int(navigation.get('min_profile_points', 10))}",
                    f"Карта: {self.vars['map_layer'].get()}",
                    "Режимы: Demo / File / Live viewer.",
                    "Live viewer только читает входной NMEA-файл.",
                ],
            )

    def _draw_text_view(self, title: str, lines: list[str]) -> None:
        canvas = self.map_canvas
        width = max(500, canvas.winfo_width())
        height = max(260, canvas.winfo_height())
        canvas.delete("all")
        for y in range(height):
            canvas.create_line(0, y, width, y, fill=_blend_hex("#081121", "#101b33", y / max(1, height - 1)))
        canvas.create_rectangle(18, 18, width - 18, height - 18, outline="#29466e", width=1)
        canvas.create_line(18, 18, width - 18, 18, fill=CYAN, width=2)
        canvas.create_text(34, 32, text=title, fill=TEXT, anchor="nw", font=("Segoe UI", 20, "bold"))
        canvas.create_text(width - 34, 38, text="МАВЕРИК / ANALYTICS", fill=MUTED, anchor="ne", font=("Segoe UI", 9, "bold"))
        canvas.create_line(34, 78, width - 34, 78, fill="#243a5f")
        y = 104
        for line in lines[:16]:
            canvas.create_rectangle(34, y - 8, width - 34, y + 20, fill="#0c1629", outline="#172947")
            canvas.create_text(50, y, text=line, fill="#dbeaff", anchor="nw", font=("Segoe UI", 11))
            y += 34

    def _draw_correlation_view(self) -> None:
        canvas = self.map_canvas
        width = max(500, canvas.winfo_width())
        height = max(260, canvas.winfo_height())
        canvas.delete("all")
        for y in range(height):
            canvas.create_line(0, y, width, y, fill=_blend_hex("#081121", "#101b33", y / max(1, height - 1)))
        canvas.create_rectangle(0, 0, width, height, outline="#29466e")
        canvas.create_text(24, 18, text="Корреляция DEM / NMEA", fill=TEXT, anchor="nw", font=("Segoe UI", 17, "bold"))
        canvas.create_line(24, 48, 280, 48, fill=MAGENTA, width=2)
        if self.result is None:
            canvas.create_text(width // 2, height // 2, text="Ожидание анализа", fill=MUTED, font=("Segoe UI", 12))
            return

        left, top = 78, 68
        img_w = max(220, width - 160)
        img_h = max(140, height - 132)
        image = heatmap_image(self.result.heatmap).resize((img_w, img_h), Image.Resampling.LANCZOS)
        self.main_image_ref = ImageTk.PhotoImage(image)
        canvas.create_rectangle(left - 8, top - 8, left + img_w + 8, top + img_h + 8, fill="#070d1a", outline="#1f3a66")
        canvas.create_image(left, top, anchor="nw", image=self.main_image_ref)
        canvas.create_rectangle(left, top, left + img_w, top + img_h, outline=CYAN, width=1)

        offsets = self.result.heatmap_offsets_m
        azimuths = self.result.heatmap_azimuths
        oi = int(np.argmin(np.abs(offsets - self.result.offset_m)))
        ai = int(np.argmin(np.abs(azimuths - self.result.azimuth_deg)))
        mark_x = left + oi / max(1, offsets.size - 1) * img_w
        mark_y = top + ai / max(1, azimuths.size - 1) * img_h
        canvas.create_oval(mark_x - 12, mark_y - 12, mark_x + 12, mark_y + 12, outline=MAGENTA, width=2)
        canvas.create_oval(mark_x - 5, mark_y - 5, mark_x + 5, mark_y + 5, outline=TEXT, width=2)
        canvas.create_line(mark_x - 18, mark_y, mark_x + 18, mark_y, fill=TEXT)
        canvas.create_line(mark_x, mark_y - 18, mark_x, mark_y + 18, fill=TEXT)

        for value in [float(offsets[0]), 0.0, float(offsets[-1])]:
            x = left + (value - float(offsets[0])) / max(1e-6, float(offsets[-1] - offsets[0])) * img_w
            canvas.create_line(x, top + img_h, x, top + img_h + 6, fill=MUTED)
            canvas.create_text(x, top + img_h + 10, text=f"{value:.0f}", fill=MUTED, anchor="n", font=("Segoe UI", 8))
        for value in [0.0, 90.0, 180.0, 270.0, 359.0]:
            y = top + value / 359.0 * img_h
            canvas.create_line(left - 6, y, left, y, fill=MUTED)
            canvas.create_text(left - 10, y, text=f"{value:.0f}°", fill=MUTED, anchor="e", font=("Segoe UI", 8))

        canvas.create_text(left, top + img_h + 30, text="Смещение вдоль траектории, м", fill=MUTED, anchor="nw", font=("Segoe UI", 9))
        canvas.create_text(16, top + 2, text="Азимут", fill=MUTED, anchor="nw", font=("Segoe UI", 9))
        bar_x = left + img_w + 22
        bar_top = top
        bar_h = img_h
        stops = [
            (0.00, (9, 18, 38)),
            (0.16, (20, 58, 116)),
            (0.34, (28, 126, 165)),
            (0.52, (46, 180, 142)),
            (0.72, (214, 202, 83)),
            (0.88, (232, 124, 55)),
            (1.00, (230, 54, 69)),
        ]
        for i in range(bar_h):
            t = 1.0 - i / max(1, bar_h - 1)
            for stop_idx in range(len(stops) - 1):
                left_stop, c1 = stops[stop_idx]
                right_stop, c2 = stops[stop_idx + 1]
                if left_stop <= t <= right_stop:
                    mix = (t - left_stop) / max(1e-9, right_stop - left_stop)
                    color = tuple(int(c1[channel] + (c2[channel] - c1[channel]) * mix) for channel in range(3))
                    break
            else:
                color = stops[-1][1]
            canvas.create_line(bar_x, bar_top + i, bar_x + 12, bar_top + i, fill="#%02x%02x%02x" % color)
        canvas.create_rectangle(bar_x, bar_top, bar_x + 12, bar_top + bar_h, outline=BORDER)
        canvas.create_text(bar_x + 18, bar_top, text="max", fill=MUTED, anchor="nw", font=("Segoe UI", 8))
        canvas.create_text(bar_x + 18, bar_top + bar_h - 12, text="min", fill=MUTED, anchor="nw", font=("Segoe UI", 8))
        summary = (
            f"max={self.result.score:.2f}  "
            f"az={self.result.azimuth_deg:.0f}°  "
            f"offset={self.result.offset_m:.0f} м  "
            f"speed={self.result.speed_mps * 3.6:.0f} км/ч"
        )
        canvas.create_rectangle(width - 430, 16, width - 20, 44, fill="#0b1529", outline="#28466f")
        canvas.create_text(width - 30, 23, text=summary, fill=CYAN, anchor="ne", font=("Segoe UI", 10, "bold"))

    def _render_profile(self, canvas: Canvas, title: str, expanded: bool = False) -> None:
        width = max(500, canvas.winfo_width())
        height = max(190, canvas.winfo_height())
        canvas.delete("all")
        for y in range(height):
            canvas.create_line(0, y, width, y, fill=_blend_hex("#081121", "#0e1a2e", y / max(1, height - 1)))
        canvas.create_rectangle(0, 0, width, height, outline="#29466e")
        title_size = 16 if expanded else 10
        canvas.create_text(14, 12, anchor="nw", text=title, fill=TEXT, font=("Segoe UI", title_size, "bold"))
        canvas.create_line(14, 34 if not expanded else 46, 220 if not expanded else 360, 34 if not expanded else 46, fill=CYAN, width=2)

        pad_l, pad_r = 64 if expanded else 54, 24 if expanded else 18
        pad_t, pad_b = 58 if expanded else 38, 46 if expanded else 34
        plot_w = width - pad_l - pad_r
        plot_h = height - pad_t - pad_b

        def draw_grid() -> None:
            canvas.create_rectangle(pad_l, pad_t, width - pad_r, height - pad_b, fill="#091426", outline="#29466e")
            for i in range(1, 6):
                y = pad_t + i * plot_h / 6
                canvas.create_line(pad_l, y, width - pad_r, y, fill="#1a2b45")
            for i in range(1, 8):
                x = pad_l + i * plot_w / 8
                canvas.create_line(x, pad_t, x, height - pad_b, fill="#14253d")

        reference = self.reference_profile_m
        reference_distances = self.reference_profile_distances_m
        actual = self.actual_profile_m
        actual_distances = self.actual_profile_distances_m
        if reference.size > 1 and reference_distances.size == reference.size:
            draw_grid()
            value_sets = [reference[np.isfinite(reference)]]
            if actual.size > 1 and actual_distances.size == actual.size:
                value_sets.append(actual[np.isfinite(actual)])
            finite_chunks = [values for values in value_sets if values.size]
            if not finite_chunks:
                canvas.create_text(width // 2, height // 2, text="Нет данных профиля", fill=MUTED)
                return
            finite_values = np.concatenate(finite_chunks)
            lo = float(np.nanmin(finite_values))
            hi = float(np.nanmax(finite_values))
            span = hi - lo or 1.0
            lo -= span * 0.06
            hi += span * 0.06
            span = hi - lo or 1.0
            route_total_m = max(float(reference_distances[-1]), self._route_distance_m(), 1.0)

            def to_distance_points(distances: np.ndarray, values: np.ndarray) -> list[tuple[float, float]]:
                pts: list[tuple[float, float]] = []
                for distance, value in zip(distances, values):
                    if not np.isfinite(value):
                        continue
                    x = pad_l + max(0.0, min(1.0, float(distance) / route_total_m)) * plot_w
                    y = height - pad_b - (float(value) - lo) / span * plot_h
                    pts.append((x, y))
                return pts

            reference_pts = to_distance_points(reference_distances, reference)
            if len(reference_pts) > 1:
                canvas.create_line(
                    *[coord for point in reference_pts for coord in point],
                    fill="#6f5d25",
                    width=8 if expanded else 6,
                    smooth=True,
                )
                canvas.create_line(
                    *[coord for point in reference_pts for coord in point],
                    fill=YELLOW,
                    width=5 if expanded else 4,
                    smooth=True,
                )

            actual_pts = to_distance_points(actual_distances, actual)
            if len(actual_pts) > 1:
                canvas.create_line(
                    *[coord for point in actual_pts for coord in point],
                    fill="#0a6470",
                    width=6 if expanded else 4,
                    smooth=True,
                )
                canvas.create_line(
                    *[coord for point in actual_pts for coord in point],
                    fill=CYAN,
                    width=3 if expanded else 2,
                    smooth=True,
                )
                progress_m = float(actual_distances[-1])
                marker_x = pad_l + max(0.0, min(1.0, progress_m / route_total_m)) * plot_w
                canvas.create_line(marker_x, pad_t, marker_x, height - pad_b, fill=GREEN, dash=(4, 4))
                canvas.create_text(
                    marker_x,
                    height - pad_b + 14,
                    text=f"{progress_m:.0f} м",
                    fill=GREEN,
                    anchor="n",
                    font=("Segoe UI", 8),
                )

                reference_at_actual = np.interp(actual_distances, reference_distances, reference)
                rmse = float(np.sqrt(np.nanmean((actual - reference_at_actual) ** 2)))
                status = "профили совпадают" if rmse <= max(20.0, span * 0.08) else "есть расхождение"
                canvas.create_text(
                    width - 24,
                    height - pad_b + 12,
                    text=f"ошибка {rmse:.1f} м / {status}",
                    fill=GREEN if "совпадают" in status else RED,
                    anchor="ne",
                    font=("Segoe UI", 8, "bold"),
                )

            canvas.create_text(width - 230, 18, text="Фактический профиль", fill=CYAN, anchor="w", font=("Segoe UI", 9))
            canvas.create_text(width - 230, 36, text="Эталонный DEM", fill=YELLOW, anchor="w", font=("Segoe UI", 9))
            canvas.create_text(14, pad_t, text=f"{hi:.0f} м", fill=MUTED, anchor="nw", font=("Segoe UI", 8))
            canvas.create_text(14, height - pad_b - 12, text=f"{lo:.0f} м", fill=MUTED, anchor="nw", font=("Segoe UI", 8))
            canvas.create_text(pad_l, height - pad_b + 12, text="0 м", fill=MUTED, anchor="n", font=("Segoe UI", 8))
            canvas.create_text(
                width - pad_r,
                height - pad_b + 12,
                text=f"{route_total_m:.0f} м",
                fill=MUTED,
                anchor="n",
                font=("Segoe UI", 8),
            )
            return

        if self.result is None:
            canvas.create_text(width // 2, height // 2, text="Ожидание анализа", fill=MUTED)
            return

        observed = self.result.observed_profile
        candidate = self.result.candidate_profile
        draw_grid()
        all_values = np.concatenate([observed, candidate])
        lo = float(np.nanmin(all_values))
        hi = float(np.nanmax(all_values))
        span = hi - lo or 1.0

        def to_points(values: np.ndarray) -> list[tuple[float, float]]:
            pts = []
            for idx, value in enumerate(values):
                x = pad_l + idx / max(1, values.size - 1) * plot_w
                y = height - pad_b - (float(value) - lo) / span * plot_h
                pts.append((x, y))
            return pts

        for pts, color in [(to_points(observed), CYAN), (to_points(candidate), YELLOW)]:
            if len(pts) > 1:
                flat = [coord for point in pts for coord in point]
                glow = "#0a6470" if color == CYAN else "#6f5d25"
                canvas.create_line(*flat, fill=glow, width=6 if expanded else 4, smooth=True)
                canvas.create_line(*flat, fill=color, width=3 if expanded else 2, smooth=True)
        canvas.create_text(width - 230, 18, text="Измеренный профиль", fill=CYAN, anchor="w", font=("Segoe UI", 9))
        canvas.create_text(width - 230, 36, text="Эталонный DEM", fill=YELLOW, anchor="w", font=("Segoe UI", 9))
        canvas.create_text(14, pad_t, text=f"{hi:.0f} м", fill=MUTED, anchor="nw", font=("Segoe UI", 8))
        canvas.create_text(14, height - pad_b - 12, text=f"{lo:.0f} м", fill=MUTED, anchor="nw", font=("Segoe UI", 8))

    def _draw_map(self) -> None:
        canvas = self.map_canvas
        width = max(500, canvas.winfo_width())
        height = max(260, canvas.winfo_height())
        canvas.delete("all")
        canvas.create_rectangle(0, 0, width, height, fill=PANEL, outline=BORDER)
        dem_h, dem_w = self.dem.shape
        cell = float(self.config["cell_size_m"])
        map_w_m = dem_w * cell
        map_h_m = dem_h * cell
        x0_m, y0_m, x1_m, y1_m = self._visible_bounds_m(width, height)
        rect_x, rect_y, rect_w, rect_h = self._map_rect_px(width, height)

        map_bounds = (
            max(0.0, x0_m),
            max(0.0, y0_m),
            min(map_w_m, x1_m),
            min(map_h_m, y1_m),
        )
        image = self._map_background_image(map_bounds, rect_w, rect_h)
        composed = Image.new("RGB", (width, height), _hex_rgb(PANEL))
        backdrop = ImageDraw.Draw(composed, "RGBA")
        for yy in range(height):
            t = yy / max(1, height - 1)
            c1 = _hex_rgb("#081121")
            c2 = _hex_rgb("#101b33")
            color = tuple(int(c1[channel] + (c2[channel] - c1[channel]) * t) for channel in range(3))
            backdrop.line((0, yy, width, yy), fill=(*color, 255))
        composed.paste(image, (rect_x, rect_y))
        image = composed
        draw = ImageDraw.Draw(image, "RGBA")
        draw.rectangle((rect_x, rect_y, rect_x + rect_w, rect_y + rect_h), outline=(42, 230, 255, 150), width=1)
        dem_min = self.dem_min_m
        dem_max = self.dem_max_m

        def to_px(x_m: float, y_m: float) -> tuple[int, int]:
            return (
                int((x_m - x0_m) / max(1e-6, x1_m - x0_m) * width),
                int((y_m - y0_m) / max(1e-6, y1_m - y0_m) * height),
            )

        grid_step_m = self._nice_grid_step(max(x1_m - x0_m, y1_m - y0_m))
        grid_x0 = max(0.0, map_bounds[0])
        grid_y0 = max(0.0, map_bounds[1])
        grid_x1 = min(map_w_m, map_bounds[2])
        grid_y1 = min(map_h_m, map_bounds[3])
        for x_m in np.arange(math.floor(grid_x0 / grid_step_m) * grid_step_m, grid_x1 + 0.1, grid_step_m):
            x, _ = to_px(float(x_m), grid_y0)
            draw.line((x, rect_y, x, rect_y + rect_h), fill=(215, 235, 245, 34), width=1)
            if rect_x + 8 < x < rect_x + rect_w - 30:
                draw.text((x + 4, rect_y + rect_h - 22), f"{x_m:.0f}", fill=(225, 238, 248, 145))
        for y_m in np.arange(math.floor(grid_y0 / grid_step_m) * grid_step_m, grid_y1 + 0.1, grid_step_m):
            _, y = to_px(grid_x0, float(y_m))
            draw.line((rect_x, y, rect_x + rect_w, y), fill=(215, 235, 245, 34), width=1)
            if rect_y + 8 < y < rect_y + rect_h - 20:
                draw.text((rect_x + 8, y + 2), f"{y_m:.0f}", fill=(225, 238, 248, 145))

        self._draw_dem_lod_details(
            draw,
            (x0_m, y0_m, x1_m, y1_m),
            map_bounds,
            (width, height),
            (rect_x, rect_y, rect_w, rect_h),
            to_px,
        )

        route_start_px = to_px(*self.route_start_m)
        route_end_px = to_px(*self.route_end_m)
        route_line = (route_start_px[0], route_start_px[1], route_end_px[0], route_end_px[1])
        draw.line(route_line, fill=(2, 8, 18, 230), width=13)
        draw.line(route_line, fill=(30, 230, 255, 115), width=9)
        draw.line(route_line, fill=(45, 245, 150, 245), width=5)
        draw.line(route_line, fill=(230, 255, 250, 220), width=2)
        if len(self.flight_trail_m) > 1:
            trail = [to_px(float(x), float(y)) for x, y in self.flight_trail_m]
            flat_trail = [coord for point in trail for coord in point]
            draw.line(flat_trail, fill=(52, 230, 112, 235), width=6)
            draw.line(flat_trail, fill=(235, 255, 245, 220), width=2)

        for label, point, fill in [
            ("START", route_start_px, (46, 220, 90, 255)),
            ("END", route_end_px, (228, 54, 73, 255)),
        ]:
            px, py = point
            active = (label == "START" and self.drag_route_point == "start") or (
                label == "END" and self.drag_route_point == "end"
            )
            radius = 13 if active else 11
            draw.ellipse((px - radius - 6, py - radius - 6, px + radius + 6, py + radius + 6), fill=(*fill[:3], 70))
            draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill=fill, outline=(255, 255, 255, 255), width=3)
            draw.rounded_rectangle((px + 14, py - 14, px + 78, py + 12), radius=6, fill=(5, 12, 25, 215), outline=(90, 140, 190, 160), width=1)
            draw.text((px + 20, py - 8), label, fill=(235, 245, 250, 255))

        if self.flight_current_m is not None:
            drone_px = to_px(*self.flight_current_m)
            self._draw_drone_model(draw, drone_px[0], drone_px[1], self._route_azimuth_deg())
            progress = self.flight_distance_m / max(1e-6, self._route_distance_m()) * 100.0
            draw.rectangle((drone_px[0] + 18, drone_px[1] + 14, drone_px[0] + 138, drone_px[1] + 38), fill=(4, 12, 18, 205))
            draw.text((drone_px[0] + 24, drone_px[1] + 18), f"ACT {progress:.1f}%", fill=(235, 255, 245, 255))

        mid_x = (route_start_px[0] + route_end_px[0]) / 2.0
        mid_y = (route_start_px[1] + route_end_px[1]) / 2.0
        distance_label = f"{self._route_distance_m():.0f} m"
        draw.rounded_rectangle((mid_x - 64, mid_y - 32, mid_x + 64, mid_y - 4), radius=7, fill=(5, 12, 25, 220), outline=(36, 230, 255, 150), width=1)
        draw.text((mid_x - 50, mid_y - 26), distance_label, fill=(255, 255, 255, 255))
        end_label = f"X: {self.route_end_m[0]:.0f} m  Y: {self.route_end_m[1]:.0f} m"
        if self.georef is not None:
            geo_end = self.georef.xy_m_to_lonlat(*self.route_end_m)
            if geo_end is not None:
                lon, lat = geo_end
                end_label = f"END lat {lat:.4f}  lon {lon:.4f}"
        draw.rounded_rectangle((width - 268, height - 38, width - 8, height - 8), radius=7, fill=(5, 12, 25, 200), outline=(80, 116, 160, 120), width=1)
        draw.text((width - 242, height - 29), end_label, fill=(220, 236, 246))

        if self.map_cursor_m is not None:
            cx, cy = to_px(*self.map_cursor_m)
            draw.line((cx - 14, cy, cx + 14, cy), fill=(255, 255, 255, 230), width=1)
            draw.line((cx, cy - 14, cx, cy + 14), fill=(255, 255, 255, 230), width=1)
            draw.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), outline=(255, 255, 255, 230), width=2)
            xi = max(0, min(dem_w - 1, int(self.map_cursor_m[0] / cell)))
            yi = max(0, min(dem_h - 1, int(self.map_cursor_m[1] / cell)))
            draw.rounded_rectangle((cx + 10, cy - 18, cx + 92, cy + 6), radius=5, fill=(4, 12, 18, 205), outline=(220, 240, 255, 120), width=1)
            draw.text((cx + 15, cy - 14), f"H {self.dem[yi, xi]:.0f} m", fill=(232, 242, 250))

        m_per_px = (x1_m - x0_m) / max(1, width)
        ground_m_per_px = self._map_to_ground_m(m_per_px)
        if ground_m_per_px >= 1000.0:
            scale_text = f"{ground_m_per_px / 1000.0:.1f} km/px"
        else:
            scale_text = f"{ground_m_per_px:.0f} m/px"
        header_text = f"DEM map / {self.map_lod_label} / scale {scale_text}"
        draw.rounded_rectangle((12, 12, min(width - 12, 760), 50), radius=9, fill=(5, 12, 25, 205), outline=(45, 88, 140, 130), width=1)
        draw.line((26, 50, min(width - 28, 746), 50), fill=(36, 230, 255, 150), width=2)
        draw.text((24, 21), header_text, fill=(232, 242, 250))
        self.map_zoom_hitboxes = {}
        if self.flight_active or self.flight_current_m is not None:
            draw.rounded_rectangle((24, 58, min(width - 24, 470), 90), radius=8, fill=(5, 12, 25, 205), outline=(45, 160, 110, 150), width=1)
            total_m = self._route_distance_m()
            live_dev = self._actual_cross_offset_at_distance(self.flight_distance_m)
            flight_text = (
                f"ACT {self.flight_distance_m:.0f}/{total_m:.0f} m  "
                f"XTE {live_dev:+.0f} m  WIND {self.flight_wind_mps:+.1f} m/s"
            )
            if not self.flight_active and self.flight_distance_m >= self._route_distance_m() - 1.0:
                flight_text = f"ACT FINISH {total_m:.0f} m  XTE {live_dev:+.0f} m"
            draw.text((36, 66), flight_text, fill=(52, 230, 112, 255))
        if self.vars["map_layer"].get() == "OSM" and self.map_lod_label.startswith("OpenStreetMap"):
            draw.rectangle((12, height - 72, 230, height - 50), fill=(255, 255, 255, 190))
            draw.text((20, height - 68), "© OpenStreetMap contributors", fill=(20, 35, 45, 255))

        legend_x, legend_y = width - 42, 64
        legend_h, legend_w = 150, 14
        colors = [(236, 238, 219), (186, 178, 132), (180, 142, 75), (124, 134, 69), (30, 94, 69), (15, 48, 54)]
        for i in range(legend_h):
            t = i / max(1, legend_h - 1)
            pos = t * (len(colors) - 1)
            idx = min(len(colors) - 2, int(pos))
            mix = pos - idx
            color = tuple(int(colors[idx][c] * (1 - mix) + colors[idx + 1][c] * mix) for c in range(3))
            draw.line((legend_x, legend_y + i, legend_x + legend_w, legend_y + i), fill=(*color, 230))
        draw.rectangle((legend_x - 1, legend_y - 1, legend_x + legend_w + 1, legend_y + legend_h + 1), outline=(230, 240, 248, 180))
        draw.text((legend_x - 4, legend_y - 18), f"{dem_max:.0f}m", fill=(232, 242, 250))
        draw.text((legend_x - 4, legend_y + legend_h + 4), f"{dem_min:.0f}m", fill=(232, 242, 250))

        scale_ground_m = self._nice_grid_step(self._map_to_ground_m((x1_m - x0_m) / 4.0))
        scale_map_m = self._ground_to_map_m(scale_ground_m)
        scale_px = int(scale_map_m / max(1e-6, x1_m - x0_m) * width)
        x0, y0 = 22, height - 42
        draw.line((x0, y0, x0 + scale_px, y0), fill=(240, 240, 240, 230), width=5)
        draw.text((x0, y0 - 22), f"0        {scale_ground_m:.0f} m", fill=(232, 242, 250))

        self.map_image_ref = ImageTk.PhotoImage(image)
        canvas.create_image(0, 0, anchor="nw", image=self.map_image_ref)

    def _draw_profile(self) -> None:
        self._render_profile(self.profile_canvas, "Профиль маршрута: эталон / факт")

    def _draw_heatmap(self) -> None:
        canvas = self.heatmap_canvas
        width = max(300, canvas.winfo_width())
        height = max(170, canvas.winfo_height())
        canvas.delete("all")
        for y in range(height):
            canvas.create_line(0, y, width, y, fill=_blend_hex("#081121", "#101b33", y / max(1, height - 1)))
        canvas.create_rectangle(0, 0, width, height, outline="#29466e")
        canvas.create_text(14, 10, text="Тепловая карта корреляции", anchor="nw", fill=TEXT, font=("Segoe UI", 10, "bold"))
        canvas.create_line(14, 31, 210, 31, fill=MAGENTA, width=2)
        if self.result is None:
            canvas.create_text(width // 2, height // 2, text="Нет данных", fill=MUTED)
            return
        img_w = width - 36
        img_h = height - 56
        image = heatmap_image(self.result.heatmap).resize((img_w, img_h), Image.Resampling.LANCZOS)
        self.heatmap_image_ref = ImageTk.PhotoImage(image)
        canvas.create_rectangle(14, 40, 22 + img_w, 48 + img_h, fill="#070d1a", outline="#172947")
        canvas.create_image(18, 44, anchor="nw", image=self.heatmap_image_ref)
        canvas.create_rectangle(18, 44, 18 + img_w, 44 + img_h, outline=CYAN)
        heatmap = np.asarray(self.result.heatmap, dtype=float)
        if heatmap.size and np.any(np.isfinite(heatmap)):
            best_index = np.unravel_index(int(np.nanargmax(heatmap)), heatmap.shape)
            mark_x = 18 + (best_index[1] + 0.5) / max(1, heatmap.shape[1]) * img_w
            mark_y = 44 + (best_index[0] + 0.5) / max(1, heatmap.shape[0]) * img_h
            canvas.create_oval(mark_x - 7, mark_y - 7, mark_x + 7, mark_y + 7, outline=MAGENTA, width=2)
            canvas.create_oval(mark_x - 3, mark_y - 3, mark_x + 3, mark_y + 3, outline=TEXT, width=2)
        canvas.create_text(20, height - 10, text="смещение", fill=MUTED, anchor="sw", font=("Segoe UI", 8, "bold"))
        canvas.create_text(width - 104, height - 10, text=f"max {self.result.score:.3f}", fill=CYAN, anchor="sw", font=("Segoe UI", 8, "bold"))


def run_dashboard(project_root: Path) -> None:
    root = Tk()
    AeroReliefNavDashboard(root, project_root)
    root.mainloop()
