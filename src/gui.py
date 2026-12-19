"""
Høykontrast, brukervennlig Tkinter + Matplotlib GUI for å utforske og visualisere
JPEG-1 + Golin-Rote DP med ulik vekting av 0 og 1 på tvers av testbilder og fargekontekster.

Forbedringer for kontrast og null overlapp:
- WCAG AAA-tilpassede temaer: Høykontrast Lys (standard) og Høykontrast Mørk (1-klikks bryter)
- Dynamisk tekstbryting (wraplength) og rullebare sidepaneler/tabeller
- 2x4 KPI-kort i stedet for én overfylt statuslinje over bilderekonstruksjonen
- Live forhåndsvisning (miniatyrbilde) av valgt testbilde / fargekontekst i sidepanelet
- Hurtigvalgknapper for kontekster og vektprofiler + dobbeltklikk i resultattabellen
"""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import numpy as np
from PIL import Image, ImageTk

from .color_contexts import (
    BUNDLED_PHOTO_SPECS,
    COLOR_CONTEXT_MAP,
    COLOR_CONTEXT_SPECS,
    SYNTHETIC_CONTEXT_SPECS,
    generate_color_context,
    load_custom_image,
)
from .experiments import (
    DEFAULT_WEIGHT_PAIRS,
    ExperimentRow,
    export_rows_to_csv,
    format_weight_label,
    parse_weight_pairs,
    run_colormode_weight_sweep,
    run_context_weight_sweep,
)
from .jpeg_pipeline import COLOR_MODES, JpegGolinRoteResult, compress_and_decompress_jpeg_golin_rote
from .plotting import (
    HEATMAP_METRICS,
    THEMES,
    render_bits_channels_figure,
    render_heatmap_figure,
    render_lines_figure,
    render_reconstruction_figure,
)


class JpegGolinRoteApp:
    """Hovedapplikasjon med høykontrast Tkinter GUI og overlappsfrie visualiseringer."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("JPEG-1 med Golin-Rote DP — Fargekontekst × Vekting (0/1) × Kompresjonsrate")
        self.root.geometry("1460x900")
        self.root.minsize(1160, 740)

        self.theme_key: str = "light"
        self.style = ttk.Style()

        # Tilstand
        self.custom_image: Optional[Tuple[str, np.ndarray]] = None
        self.last_single_result: Optional[JpegGolinRoteResult] = None
        self.last_single_image: Optional[np.ndarray] = None
        self.last_single_label: str = ""
        self.experiment_rows: List[ExperimentRow] = []
        self.is_running: bool = False
        self._preview_photo: Optional[ImageTk.PhotoImage] = None

        # Tkinter-variabler
        self.sweep_type_var = tk.StringVar(value="scenes")
        self.color_mode_var = tk.StringVar(value=COLOR_MODES[0])
        self.quality_var = tk.IntVar(value=75)
        self.image_size_var = tk.IntVar(value=224)
        self.w0_var = tk.StringVar(value="1")
        self.w1_var = tk.StringVar(value="3")
        self.weight_list_var = tk.StringVar(
            value=", ".join(format_weight_label(a, b) for a, b in DEFAULT_WEIGHT_PAIRS)
        )
        self.heatmap_metric_var = tk.StringVar(value=HEATMAP_METRICS[0][0])
        self.channel_chart_ctx_var = tk.StringVar(value="")
        self.codebook_stream_var = tk.StringVar(value="Y - AC")
        self.status_var = tk.StringVar(value="Klar. Kjører første oversikt med innebygde testbilder...")

        # Standard avkryssede kontekster: begge ekte testbilder + utvalgte fargekontekster
        default_checked = {s.key for s in BUNDLED_PHOTO_SPECS} | {
            "natural",
            "high_chroma",
            "dark_low_key",
            "warm_cr",
            "cool_cb",
            "monochrome",
            "high_texture",
        }
        self.ctx_check_vars: Dict[str, tk.BooleanVar] = {
            spec.key: tk.BooleanVar(value=(spec.key in default_checked))
            for spec in COLOR_CONTEXT_SPECS
        }
        self.custom_check_var = tk.BooleanVar(value=False)

        # Referanser til tk-widgets som trenger eksplisitt temafarge ved bytte
        self._tk_Themed_frames: List[Tuple[tk.Widget, str]] = []
        self._kpi_cards: Dict[str, Tuple[tk.Frame, tk.Label, tk.Label]] = {}

        self._configure_ttk_theme()
        self._build_layout()
        self._apply_theme_colors()
        self._update_sidebar_preview()

        self.root.after(150, self._initial_startup_run)

    # ------------------------------------------------------------------
    # Tema og kontrast (WCAG AAA)
    # ------------------------------------------------------------------
    def _configure_ttk_theme(self) -> None:
        t = THEMES[self.theme_key]
        available = self.style.theme_names()
        if "clam" in available:
            self.style.theme_use("clam")
        elif available:
            self.style.theme_use(available[0])

        self.root.configure(bg=t["window_bg"])

        self.style.configure(".", background=t["panel_bg"], foreground=t["fg"], font=("Segoe UI", 9))
        self.style.configure("TFrame", background=t["panel_bg"])
        self.style.configure("Window.TFrame", background=t["window_bg"])
        self.style.configure("Card.TFrame", background=t["card_bg"])

        self.style.configure("TLabel", background=t["panel_bg"], foreground=t["fg"], font=("Segoe UI", 9))
        self.style.configure("Bold.TLabel", background=t["panel_bg"], foreground=t["fg"], font=("Segoe UI", 9, "bold"))
        self.style.configure("Muted.TLabel", background=t["panel_bg"], foreground=t["fg_secondary"], font=("Segoe UI", 8))
        self.style.configure("Status.TLabel", background=t["window_bg"], foreground=t["fg"], font=("Segoe UI", 9, "bold"))

        self.style.configure(
            "Section.TLabelframe",
            background=t["panel_bg"],
            bordercolor=t["border"],
            borderwidth=1,
            relief="solid",
        )
        self.style.configure(
            "Section.TLabelframe.Label",
            background=t["panel_bg"],
            foreground=t["fg"],
            font=("Segoe UI", 9, "bold"),
        )

        self.style.configure(
            "TCheckbutton",
            background=t["panel_bg"],
            foreground=t["fg"],
            font=("Segoe UI", 9),
        )
        self.style.map(
            "TCheckbutton",
            background=[("active", t["card_bg"])],
            foreground=[("disabled", t["fg_secondary"]), ("active", t["fg"])],
        )

        self.style.configure(
            "TRadiobutton",
            background=t["panel_bg"],
            foreground=t["fg"],
            font=("Segoe UI", 9),
        )
        self.style.map("TRadiobutton", background=[("active", t["card_bg"])], foreground=[("active", t["fg"])])

        # Standard knapp (tydelig kontrast)
        self.style.configure(
            "TButton",
            background=t["btn_bg"],
            foreground=t["btn_fg"],
            bordercolor=t["border"],
            lightcolor=t["btn_bg"],
            darkcolor=t["btn_bg"],
            padding=(8, 5),
            font=("Segoe UI", 9, "bold"),
        )
        self.style.map(
            "TButton",
            background=[("pressed", t["border"]), ("active", t["btn_hover"]), ("disabled", t["card_bg"])],
            foreground=[("disabled", t["fg_secondary"])],
        )

        # Kompakt knapp for hurtigvalg
        self.style.configure(
            "Small.TButton",
            background=t["btn_bg"],
            foreground=t["btn_fg"],
            bordercolor=t["border"],
            padding=(6, 3),
            font=("Segoe UI", 8, "bold"),
        )
        self.style.map("Small.TButton", background=[("active", t["btn_hover"])])

        # Primær aksentknapp
        self.style.configure(
            "Accent.TButton",
            background=t["accent"],
            foreground=t["accent_fg"],
            bordercolor=t["accent"],
            lightcolor=t["accent"],
            darkcolor=t["accent"],
            padding=(10, 7),
            font=("Segoe UI", 9, "bold"),
        )
        self.style.map(
            "Accent.TButton",
            background=[("pressed", t["accent_hover"]), ("active", t["accent_hover"]), ("disabled", t["border"])],
            foreground=[("disabled", t["fg_secondary"])],
        )

        # Input-felter & Combobox
        self.style.configure(
            "TEntry",
            fieldbackground=t["entry_bg"],
            foreground=t["entry_fg"],
            bordercolor=t["border"],
            insertcolor=t["entry_fg"],
            padding=(5, 4),
        )
        self.style.configure(
            "TCombobox",
            fieldbackground=t["entry_bg"],
            background=t["btn_bg"],
            foreground=t["entry_fg"],
            arrowcolor=t["fg"],
            bordercolor=t["border"],
            padding=(5, 4),
        )
        self.style.map(
            "TCombobox",
            fieldbackground=[("readonly", t["entry_bg"])],
            foreground=[("readonly", t["entry_fg"])],
            selectbackground=[("readonly", t["accent"])],
            selectforeground=[("readonly", t["accent_fg"])],
        )

        # Notebook-faner med knivskarp kontrast mellom aktiv og inaktiv fane
        self.style.configure("TNotebook", background=t["window_bg"], borderwidth=0)
        self.style.configure(
            "TNotebook.Tab",
            background=t["tab_bg"],
            foreground=t["tab_fg"],
            padding=(14, 7),
            font=("Segoe UI", 9, "bold"),
        )
        self.style.map(
            "TNotebook.Tab",
            background=[("selected", t["tab_active_bg"]), ("active", t["btn_hover"])],
            foreground=[("selected", t["tab_active_fg"]), ("active", t["fg"])],
            expand=[("selected", [1, 1, 1, 0])],
        )

        # Treeview (tabeller)
        self.style.configure(
            "Treeview",
            background=t["tree_bg"],
            fieldbackground=t["tree_bg"],
            foreground=t["tree_fg"],
            rowheight=26,
            bordercolor=t["border"],
            font=("Segoe UI", 9),
        )
        self.style.configure(
            "Mono.Treeview",
            background=t["tree_bg"],
            fieldbackground=t["tree_bg"],
            foreground=t["tree_fg"],
            rowheight=25,
            bordercolor=t["border"],
            font=("Consolas", 9),
        )
        self.style.configure(
            "Treeview.Heading",
            background=t["tree_head_bg"],
            foreground=t["tree_head_fg"],
            font=("Segoe UI", 9, "bold"),
            padding=(6, 6),
            relief="flat",
        )
        self.style.map(
            "Treeview.Heading",
            background=[("active", t["accent"])],
            foreground=[("active", t["accent_fg"])],
        )
        self.style.map(
            "Treeview",
            background=[("selected", t["tree_sel_bg"])],
            foreground=[("selected", t["tree_sel_fg"])],
        )
        self.style.map(
            "Mono.Treeview",
            background=[("selected", t["tree_sel_bg"])],
            foreground=[("selected", t["tree_sel_fg"])],
        )

        # Progressbar & Scale
        self.style.configure("Horizontal.TProgressbar", background=t["accent"], troughcolor=t["btn_bg"])
        self.style.configure("Horizontal.TScale", background=t["panel_bg"], troughcolor=t["btn_bg"])
        self.style.configure("TPanedwindow", background=t["window_bg"])
        self.style.configure("Sash", sashthickness=6, gripcount=0)

    def _toggle_theme(self) -> None:
        self.theme_key = "dark" if self.theme_key == "light" else "light"
        self._configure_ttk_theme()
        self._apply_theme_colors()
        self._redraw_all_figures()
        self._populate_codebook_tree()
        self._populate_results_table()

    def _apply_theme_colors(self) -> None:
        t = THEMES[self.theme_key]
        self.header_frame.configure(bg=t["header_bg"])
        self.header_left.configure(bg=t["header_bg"])
        self.header_title_lbl.configure(bg=t["header_bg"], fg=t["header_fg"])
        self.header_sub_lbl.configure(bg=t["header_bg"], fg=t["header_sub"])
        next_label = "Tema: Bytt til Høykontrast Mørk" if self.theme_key == "light" else "Tema: Bytt til Høykontrast Lys"
        self.btn_theme.configure(text=next_label)

        self.left_canvas.configure(bg=t["panel_bg"])
        self.preview_box.configure(bg=t["card_bg"], highlightbackground=t["border"])
        self.preview_img_lbl.configure(bg=t["card_bg"], fg=t["fg"])
        self.preview_desc_lbl.configure(bg=t["card_bg"], fg=t["fg_secondary"])

        self.kpi_container.configure(bg=t["window_bg"])
        for key, (card, title_l, val_l) in self._kpi_cards.items():
            card.configure(bg=t["card_bg"], highlightbackground=t["border"])
            title_l.configure(bg=t["card_bg"], fg=t["fg_secondary"])
            val_l.configure(bg=t["card_bg"], fg=t["fg"])

        for tree in (self.cb_tree, self.res_tree):
            tree.tag_configure("even", background=t["tree_bg"], foreground=t["tree_fg"])
            tree.tag_configure("odd", background=t["tree_alt"], foreground=t["tree_fg"])
            tree.tag_configure("photo_even", background=t["tree_bg"], foreground=t["accent"])
            tree.tag_configure("photo_odd", background=t["tree_alt"], foreground=t["accent"])

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def _build_layout(self) -> None:
        t = THEMES[self.theme_key]

        # Toppbanner med 1-klikks høykontrast-bryter
        self.header_frame = tk.Frame(self.root, bg=t["header_bg"], padx=16, pady=10)
        self.header_frame.pack(side=tk.TOP, fill=tk.X)

        self.header_left = tk.Frame(self.header_frame, bg=t["header_bg"])
        self.header_left.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.header_title_lbl = tk.Label(
            self.header_left,
            text="JPEG-1 Pipeline med Golin-Rote DP (Ulik vekting av 0 og 1)",
            font=("Segoe UI", 13, "bold"),
            bg=t["header_bg"],
            fg=t["header_fg"],
            anchor="w",
        )
        self.header_title_lbl.pack(anchor="w")

        self.header_sub_lbl = tk.Label(
            self.header_left,
            text="Visualisering av ekte testbilder og fargekontekster opp mot (w0, w1)-vekting og kompresjonsrate",
            font=("Segoe UI", 9),
            bg=t["header_bg"],
            fg=t["header_sub"],
            anchor="w",
        )
        self.header_sub_lbl.pack(anchor="w", pady=(2, 0))

        self.btn_theme = ttk.Button(
            self.header_frame,
            text="Tema: Bytt til Høykontrast Mørk",
            command=self._toggle_theme,
        )
        self.btn_theme.pack(side=tk.RIGHT, padx=(12, 0))

        # Hovedcontainer (PanedWindow)
        main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pane.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=8)

        # Venstre kontrollpanel (romslig og rullebart med musehjul)
        left_outer = ttk.Frame(main_pane, width=395)
        main_pane.add(left_outer, weight=0)

        self.left_canvas = tk.Canvas(left_outer, highlightthickness=0, width=378, bg=t["panel_bg"])
        left_scroll = ttk.Scrollbar(left_outer, orient="vertical", command=self.left_canvas.yview)
        self.ctrl_frame = ttk.Frame(self.left_canvas, padding=(10, 8))
        self.ctrl_frame_window = self.left_canvas.create_window((0, 0), window=self.ctrl_frame, anchor="nw")

        def _sync_sidebar_width(event: tk.Event) -> None:
            self.left_canvas.itemconfigure(self.ctrl_frame_window, width=event.width)

        self.left_canvas.bind("<Configure>", _sync_sidebar_width)
        self.ctrl_frame.bind(
            "<Configure>",
            lambda _e: self.left_canvas.configure(scrollregion=self.left_canvas.bbox("all")),
        )
        self.left_canvas.configure(yscrollcommand=left_scroll.set)
        self.left_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        left_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # Musehjul-rulling i sidepanelet (Windows, macOS og Linux)
        def _on_mousewheel(event: tk.Event) -> None:
            if getattr(event, "num", None) == 4:
                self.left_canvas.yview_scroll(-2, "units")
            elif getattr(event, "num", None) == 5:
                self.left_canvas.yview_scroll(2, "units")
            elif getattr(event, "delta", 0):
                step = -1 if event.delta > 0 else 1
                self.left_canvas.yview_scroll(step * 2, "units")

        def _bind_wheel(_e: tk.Event) -> None:
            self.left_canvas.bind_all("<MouseWheel>", _on_mousewheel)
            self.left_canvas.bind_all("<Button-4>", _on_mousewheel)
            self.left_canvas.bind_all("<Button-5>", _on_mousewheel)

        def _unbind_wheel(_e: tk.Event) -> None:
            self.left_canvas.unbind_all("<MouseWheel>")
            self.left_canvas.unbind_all("<Button-4>")
            self.left_canvas.unbind_all("<Button-5>")

        left_outer.bind("<Enter>", _bind_wheel)
        left_outer.bind("<Leave>", _unbind_wheel)

        self._build_controls(self.ctrl_frame)

        # Høyre visualiseringsområde
        right_frame = ttk.Frame(main_pane, style="Window.TFrame")
        main_pane.add(right_frame, weight=1)

        self.notebook = ttk.Notebook(right_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self._build_tab_lines()
        self._build_tab_heatmap()
        self._build_tab_bits_and_channels()
        self._build_tab_reconstruction()
        self._build_tab_codebook_and_table()

        # Bunnlinje med status og fremdrift
        status_bar = ttk.Frame(self.root, style="Window.TFrame", padding=(12, 6))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        self.progress = ttk.Progressbar(status_bar, orient="horizontal", mode="determinate", length=240)
        self.progress.pack(side=tk.RIGHT, padx=(10, 0))
        self.status_lbl = ttk.Label(status_bar, textvariable=self.status_var, style="Status.TLabel")
        self.status_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)

    def _build_controls(self, parent: ttk.Frame) -> None:
        t = THEMES[self.theme_key]

        # 1. Eksperimentakse
        lf_mode = ttk.LabelFrame(parent, text="1. Eksperimentakse", style="Section.TLabelframe", padding=9)
        lf_mode.pack(fill=tk.X, pady=(0, 9))

        ttk.Radiobutton(
            lf_mode,
            text="Testbilder & fargekontekster × Vekting",
            variable=self.sweep_type_var,
            value="scenes",
        ).pack(anchor="w", pady=(0, 3))
        ttk.Radiobutton(
            lf_mode,
            text="Fargerom (YCbCr / RGB / Grå) × Vekting",
            variable=self.sweep_type_var,
            value="colormodes",
        ).pack(anchor="w")

        # 2. Testbilder & Fargekontekster (med live forhåndsvisning!)
        lf_ctx = ttk.LabelFrame(parent, text="2. Testbilder & Fargekontekster", style="Section.TLabelframe", padding=9)
        lf_ctx.pack(fill=tk.X, pady=(0, 9))

        ttk.Label(lf_ctx, text="Aktivt bilde (enkeltkjøring / fargerom-sveip):", style="Bold.TLabel").pack(anchor="w")
        self.single_ctx_combo = ttk.Combobox(
            lf_ctx,
            state="readonly",
            values=[f"{s.key} — {s.name}" for s in COLOR_CONTEXT_SPECS],
        )
        self.single_ctx_combo.current(0)
        self.single_ctx_combo.pack(fill=tk.X, pady=(3, 7))
        self.single_ctx_combo.bind("<<ComboboxSelected>>", lambda _e: self._update_sidebar_preview())

        # Miniatyr-forhåndsvisning av valgt bilde
        self.preview_box = tk.Frame(
            lf_ctx, bg=t["card_bg"], highlightthickness=1, highlightbackground=t["border"], padx=6, pady=6
        )
        self.preview_box.pack(fill=tk.X, pady=(0, 7))
        self.preview_img_lbl = tk.Label(self.preview_box, bg=t["card_bg"], fg=t["fg"])
        self.preview_img_lbl.pack(side=tk.LEFT, padx=(0, 8))
        self.preview_desc_lbl = tk.Label(
            self.preview_box,
            text="",
            bg=t["card_bg"],
            fg=t["fg_secondary"],
            justify=tk.LEFT,
            anchor="nw",
            wraplength=175,
            font=("Segoe UI", 8),
        )
        self.preview_desc_lbl.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        ttk.Button(lf_ctx, text="Last inn eget bilde (PNG/JPG/BMP)...", command=self._on_load_custom_image).pack(
            fill=tk.X, pady=(0, 4)
        )
        self.custom_lbl = ttk.Label(lf_ctx, text="Ingen ekstra bildefil lastet.", style="Muted.TLabel", wraplength=330)
        self.custom_lbl.pack(anchor="w", pady=(0, 7))

        # Hurtigvalgknapper for kontekster i sveip
        ttk.Label(lf_ctx, text="Inkludert i matrise-sveip:", style="Bold.TLabel").pack(anchor="w", pady=(0, 4))
        qrow = ttk.Frame(lf_ctx)
        qrow.pack(fill=tk.X, pady=(0, 5))
        ttk.Button(qrow, text="Velg alle", style="Small.TButton", command=lambda: self._select_contexts("all")).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3)
        )
        ttk.Button(qrow, text="Kun testbilder", style="Small.TButton", command=lambda: self._select_contexts("photos")).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=3
        )
        ttk.Button(qrow, text="Syntetiske", style="Small.TButton", command=lambda: self._select_contexts("synthetic")).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(3, 0)
        )

        # Innebygde testbilder markert tydelig først
        if BUNDLED_PHOTO_SPECS:
            ttk.Label(lf_ctx, text="Innebygde testbilder:", style="Muted.TLabel").pack(anchor="w", pady=(2, 1))
            for spec in BUNDLED_PHOTO_SPECS:
                ttk.Checkbutton(lf_ctx, text=spec.name, variable=self.ctx_check_vars[spec.key]).pack(anchor="w", pady=1)

        ttk.Label(lf_ctx, text="Syntetiske fargekontekster:", style="Muted.TLabel").pack(anchor="w", pady=(5, 1))
        for spec in SYNTHETIC_CONTEXT_SPECS:
            ttk.Checkbutton(lf_ctx, text=spec.name, variable=self.ctx_check_vars[spec.key]).pack(anchor="w", pady=1)

        self.custom_chk = ttk.Checkbutton(
            lf_ctx,
            text="Inkluder eget lastet bilde i sveip",
            variable=self.custom_check_var,
            state=tk.DISABLED,
        )
        self.custom_chk.pack(anchor="w", pady=(4, 0))

        # 3. JPEG-1 Pipeline
        lf_jpeg = ttk.LabelFrame(parent, text="3. JPEG-1 Pipeline", style="Section.TLabelframe", padding=9)
        lf_jpeg.pack(fill=tk.X, pady=(0, 9))

        row_cm = ttk.Frame(lf_jpeg)
        row_cm.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(row_cm, text="Fargemodus:", style="Bold.TLabel").pack(side=tk.LEFT)
        ttk.Combobox(row_cm, textvariable=self.color_mode_var, values=COLOR_MODES, state="readonly", width=16).pack(
            side=tk.RIGHT
        )

        row_q = ttk.Frame(lf_jpeg)
        row_q.pack(fill=tk.X)
        ttk.Label(row_q, text="JPEG-kvalitet (Q):", style="Bold.TLabel").pack(side=tk.LEFT)
        self.q_val_lbl = ttk.Label(row_q, text="75", style="Bold.TLabel")
        self.q_val_lbl.pack(side=tk.RIGHT)
        ttk.Scale(
            lf_jpeg,
            from_=10,
            to=95,
            orient="horizontal",
            variable=self.quality_var,
            command=lambda v: self.q_val_lbl.config(text=str(int(float(v)))),
        ).pack(fill=tk.X, pady=(2, 6))

        row_sz = ttk.Frame(lf_jpeg)
        row_sz.pack(fill=tk.X)
        ttk.Label(row_sz, text="Maks størrelse i sveip (px):", style="Bold.TLabel").pack(side=tk.LEFT)
        ttk.Combobox(
            row_sz,
            textvariable=self.image_size_var,
            values=[160, 192, 224, 256, 320],
            state="readonly",
            width=10,
        ).pack(side=tk.RIGHT)

        # 4. Golin-Rote DP Vekting
        lf_gr = ttk.LabelFrame(parent, text="4. Golin-Rote DP Vekting (0 og 1)", style="Section.TLabelframe", padding=9)
        lf_gr.pack(fill=tk.X, pady=(0, 9))

        row_w = ttk.Frame(lf_gr)
        row_w.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(row_w, text="Enkeltkjøring   w0 ('0'):", style="Bold.TLabel").pack(side=tk.LEFT)
        ttk.Entry(row_w, textvariable=self.w0_var, width=5).pack(side=tk.LEFT, padx=(6, 12))
        ttk.Label(row_w, text="w1 ('1'):", style="Bold.TLabel").pack(side=tk.LEFT)
        ttk.Entry(row_w, textvariable=self.w1_var, width=5).pack(side=tk.LEFT, padx=(6, 0))

        ttk.Label(lf_gr, text="Vektpar i sveip (w0:w1, kommaseparert):", style="Bold.TLabel").pack(anchor="w", pady=(2, 3))
        ttk.Entry(lf_gr, textvariable=self.weight_list_var).pack(fill=tk.X, pady=(0, 5))

        wprow = ttk.Frame(lf_gr)
        wprow.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(
            wprow, text="Standard (8)", style="Small.TButton",
            command=lambda: self.weight_list_var.set("3:1, 2:1, 3:2, 1:1, 2:3, 1:2, 1:3, 1:4"),
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3))
        ttk.Button(
            wprow, text="Rask (4)", style="Small.TButton",
            command=lambda: self.weight_list_var.set("3:1, 1:1, 1:2, 1:3"),
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=3)
        ttk.Button(
            wprow, text="Ekstrem (1:5)", style="Small.TButton",
            command=lambda: self.weight_list_var.set("4:1, 2:1, 1:1, 1:2, 1:3, 1:4, 1:5"),
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(3, 0))

        ttk.Label(
            lf_gr,
            text="1:1 = standard Huffman. 1:3 betyr at '1'-bit koster 3× mer enn '0'-bit.",
            style="Muted.TLabel",
            wraplength=330,
        ).pack(anchor="w")

        # 5. Kjør & Eksporter
        lf_act = ttk.LabelFrame(parent, text="5. Kjør & Eksporter", style="Section.TLabelframe", padding=9)
        lf_act.pack(fill=tk.X, pady=(0, 8))

        self.btn_run_sweep = ttk.Button(
            lf_act,
            text="Kjør fargekontekst × vekting-eksperiment",
            style="Accent.TButton",
            command=self._on_run_sweep,
        )
        self.btn_run_sweep.pack(fill=tk.X, pady=(0, 6))

        self.btn_run_single = ttk.Button(
            lf_act,
            text="Kjør enkel JPEG-1 + Golin-Rote",
            command=self._on_run_single,
        )
        self.btn_run_single.pack(fill=tk.X, pady=(0, 6))

        row_exp = ttk.Frame(lf_act)
        row_exp.pack(fill=tk.X)
        ttk.Button(row_exp, text="Eksporter CSV", command=self._on_export_csv).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4)
        )
        ttk.Button(row_exp, text="Lagre aktiv graf (PNG)", command=self._on_export_png).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0)
        )

    # ------------------------------------------------------------------
    # Faner
    # ------------------------------------------------------------------
    def _build_tab_lines(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Kompresjonsrate vs. Vekting")
        self.fig_lines = Figure(figsize=(9.8, 6.8), dpi=100)
        self.canvas_lines = FigureCanvasTkAgg(self.fig_lines, master=tab)
        self.canvas_lines.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(self.canvas_lines, tab).update()

    def _build_tab_heatmap(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Varmekart (Kontekst × Vekt)")

        top = ttk.Frame(tab, padding=(10, 8))
        top.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(top, text="Velg metrikk i varmekart:", style="Bold.TLabel").pack(side=tk.LEFT)
        combo = ttk.Combobox(
            top,
            textvariable=self.heatmap_metric_var,
            values=[m[0] for m in HEATMAP_METRICS],
            state="readonly",
            width=42,
        )
        combo.pack(side=tk.LEFT, padx=10)
        combo.bind("<<ComboboxSelected>>", lambda _e: self._draw_heatmap_tab())

        self.fig_heatmap = Figure(figsize=(9.8, 6.5), dpi=100)
        self.canvas_heatmap = FigureCanvasTkAgg(self.fig_heatmap, master=tab)
        self.canvas_heatmap.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(self.canvas_heatmap, tab).update()

    def _build_tab_bits_and_channels(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="0/1-Bitfordeling & Kanaler")

        top = ttk.Frame(tab, padding=(10, 8))
        top.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(top, text="Velg fargekontekst for kanalvis Y/Cb/Cr-analyse:", style="Bold.TLabel").pack(side=tk.LEFT)
        self.channel_ctx_combo = ttk.Combobox(
            top,
            textvariable=self.channel_chart_ctx_var,
            state="readonly",
            width=36,
        )
        self.channel_ctx_combo.pack(side=tk.LEFT, padx=10)
        self.channel_ctx_combo.bind("<<ComboboxSelected>>", lambda _e: self._draw_bits_and_channels_tab())

        self.fig_bits = Figure(figsize=(9.8, 6.5), dpi=100)
        self.canvas_bits = FigureCanvasTkAgg(self.fig_bits, master=tab)
        self.canvas_bits.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(self.canvas_bits, tab).update()

    def _build_tab_reconstruction(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Bilde & JPEG-1 Pipeline")

        t = THEMES[self.theme_key]
        # 2x4 KPI-kort i stedet for én lang overfylt tekstlinje -> null overlapp
        self.kpi_container = tk.Frame(tab, bg=t["window_bg"], padx=8, pady=6)
        self.kpi_container.pack(side=tk.TOP, fill=tk.X)

        kpi_defs = [
            ("context", "Bilde / Fargemodus"),
            ("cr", "Kompresjonsrate (CR)"),
            ("huff", "Huffman-referanse (1:1)"),
            ("bpp", "Bits per piksel (BPP)"),
            ("zeros", "Andel 0-biter (prefiks)"),
            ("saving", "Spart vektkost vs. Huff"),
            ("psnr", "Bildekvalitet (PSNR / MSE)"),
            ("roundtrip", "Entropidekoding"),
        ]
        for idx, (k, title) in enumerate(kpi_defs):
            r, c = divmod(idx, 4)
            self.kpi_container.columnconfigure(c, weight=1, uniform="kpi")
            card = tk.Frame(
                self.kpi_container,
                bg=t["card_bg"],
                highlightthickness=1,
                highlightbackground=t["border"],
                padx=8,
                pady=5,
            )
            card.grid(row=r, column=c, sticky="nsew", padx=4, pady=3)
            tl = tk.Label(card, text=title, font=("Segoe UI", 8, "bold"), bg=t["card_bg"], fg=t["fg_secondary"], anchor="w")
            tl.pack(fill=tk.X)
            vl = tk.Label(card, text="—", font=("Segoe UI", 10, "bold"), bg=t["card_bg"], fg=t["fg"], anchor="w")
            vl.pack(fill=tk.X, pady=(1, 0))
            self._kpi_cards[k] = (card, tl, vl)

        self.fig_recon = Figure(figsize=(9.8, 6.0), dpi=100)
        self.canvas_recon = FigureCanvasTkAgg(self.fig_recon, master=tab)
        self.canvas_recon.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(self.canvas_recon, tab).update()

    def _build_tab_codebook_and_table(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Kodebok & Resultattabell")

        split = ttk.PanedWindow(tab, orient=tk.VERTICAL)
        split.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # Øvre panel: Kodebok
        top_frame = ttk.LabelFrame(
            split,
            text="Golin-Rote DP vs. Standard Huffman Kodebok (fra aktiv enkeltkjøring)",
            style="Section.TLabelframe",
            padding=8,
        )
        split.add(top_frame, weight=1)

        bar = ttk.Frame(top_frame)
        bar.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(bar, text="Velg kanal/strøm:", style="Bold.TLabel").pack(side=tk.LEFT)
        self.cb_stream_combo = ttk.Combobox(bar, textvariable=self.codebook_stream_var, state="readonly", width=16)
        self.cb_stream_combo.pack(side=tk.LEFT, padx=8)
        self.cb_stream_combo.bind("<<ComboboxSelected>>", lambda _e: self._populate_codebook_tree())
        self.cb_info_lbl = ttk.Label(bar, text="", style="Muted.TLabel")
        self.cb_info_lbl.pack(side=tk.LEFT, padx=6, fill=tk.X, expand=True)
        bar.bind("<Configure>", lambda e: self.cb_info_lbl.configure(wraplength=max(240, e.width - 280)))

        cb_wrap = ttk.Frame(top_frame)
        cb_wrap.pack(fill=tk.BOTH, expand=True)
        cb_cols = ("symbol", "freq", "gr_code", "gr_len", "gr_wcost", "huff_code", "huff_len")
        self.cb_tree = ttk.Treeview(cb_wrap, columns=cb_cols, show="headings", height=8, style="Mono.Treeview")
        cb_headers = {
            "symbol": "Symbol",
            "freq": "Frekvens",
            "gr_code": "Golin-Rote kodeord",
            "gr_len": "GR lengde",
            "gr_wcost": "GR vektkost",
            "huff_code": "Huffman kodeord",
            "huff_len": "Huff lengde",
        }
        cb_widths = {"symbol": 100, "freq": 85, "gr_code": 200, "gr_len": 85, "gr_wcost": 100, "huff_code": 200, "huff_len": 90}
        for c in cb_cols:
            self.cb_tree.heading(c, text=cb_headers[c])
            self.cb_tree.column(c, width=cb_widths[c], minwidth=70, anchor="center")

        cb_vsb = ttk.Scrollbar(cb_wrap, orient="vertical", command=self.cb_tree.yview)
        cb_hsb = ttk.Scrollbar(cb_wrap, orient="horizontal", command=self.cb_tree.xview)
        self.cb_tree.configure(yscrollcommand=cb_vsb.set, xscrollcommand=cb_hsb.set)
        self.cb_tree.grid(row=0, column=0, sticky="nsew")
        cb_vsb.grid(row=0, column=1, sticky="ns")
        cb_hsb.grid(row=1, column=0, sticky="ew")
        cb_wrap.rowconfigure(0, weight=1)
        cb_wrap.columnconfigure(0, weight=1)

        # Nedre panel: Full resultattabell (med dobbeltklikk for å inspisere)
        bot_frame = ttk.LabelFrame(
            split,
            text="Eksperimentresultater — Dobbeltklikk på en rad for å åpne bilde og kodebok",
            style="Section.TLabelframe",
            padding=8,
        )
        split.add(bot_frame, weight=1)

        res_wrap = ttk.Frame(bot_frame)
        res_wrap.pack(fill=tk.BOTH, expand=True)
        res_cols = ("ctx", "mode", "w", "cr", "hcr", "dcr", "bpp", "zpct", "wsav", "psnr", "exact")
        self.res_tree = ttk.Treeview(res_wrap, columns=res_cols, show="headings", height=10)
        res_headers = {
            "ctx": "Fargekontekst",
            "mode": "Fargemodus",
            "w": "Vekt (w0:w1)",
            "cr": "CR",
            "hcr": "Huff CR",
            "dcr": "ΔCR (%)",
            "bpp": "BPP",
            "zpct": "% 0-biter",
            "wsav": "Spart kost %",
            "psnr": "PSNR (dB)",
            "exact": "Status",
        }
        res_widths = {
            "ctx": 195, "mode": 100, "w": 88, "cr": 74, "hcr": 76, "dcr": 76,
            "bpp": 70, "zpct": 80, "wsav": 98, "psnr": 82, "exact": 98,
        }
        for c in res_cols:
            self.res_tree.heading(c, text=res_headers[c])
            self.res_tree.column(c, width=res_widths[c], minwidth=65, anchor="center")

        res_vsb = ttk.Scrollbar(res_wrap, orient="vertical", command=self.res_tree.yview)
        res_hsb = ttk.Scrollbar(res_wrap, orient="horizontal", command=self.res_tree.xview)
        self.res_tree.configure(yscrollcommand=res_vsb.set, xscrollcommand=res_hsb.set)
        self.res_tree.grid(row=0, column=0, sticky="nsew")
        res_vsb.grid(row=0, column=1, sticky="ns")
        res_hsb.grid(row=1, column=0, sticky="ew")
        res_wrap.rowconfigure(0, weight=1)
        res_wrap.columnconfigure(0, weight=1)

        self.res_tree.bind("<Double-1>", self._on_result_row_double_click)

    # ------------------------------------------------------------------
    # Hendelser og hjelpere
    # ------------------------------------------------------------------
    def _select_contexts(self, mode: str) -> None:
        photo_keys = {s.key for s in BUNDLED_PHOTO_SPECS}
        synth_keys = {s.key for s in SYNTHETIC_CONTEXT_SPECS}
        for k, var in self.ctx_check_vars.items():
            if mode == "all":
                var.set(True)
            elif mode == "photos":
                var.set(k in photo_keys)
            elif mode == "synthetic":
                var.set(k in synth_keys)
        if mode == "all" and self.custom_image is not None:
            self.custom_check_var.set(True)

    def _get_selected_single_image(self, for_preview: bool = False) -> Tuple[np.ndarray, str, str]:
        sel = self.single_ctx_combo.get()
        key = sel.split(" — ")[0].strip()
        if key == "__custom__" and self.custom_image is not None:
            fname, arr = self.custom_image
            return arr, f"Eget bilde ({fname})", f"Eget opplastet bilde ({arr.shape[1]}×{arr.shape[0]} px)."
        spec = COLOR_CONTEXT_MAP.get(key, COLOR_CONTEXT_SPECS[0])
        target_sz = 192 if for_preview else max(int(self.image_size_var.get()), 256 if spec.is_photo else int(self.image_size_var.get()))
        img = generate_color_context(spec.key, size=target_sz)
        return img, spec.name, spec.description

    def _update_sidebar_preview(self) -> None:
        try:
            arr, name, desc = self._get_selected_single_image(for_preview=True)
            pil_im = Image.fromarray(arr)
            pil_im.thumbnail((136, 92), Image.Resampling.LANCZOS)
            self._preview_photo = ImageTk.PhotoImage(pil_im)
            self.preview_img_lbl.configure(image=self._preview_photo)
            self.preview_desc_lbl.configure(text=f"{name}\n\n{desc}")
        except Exception as exc:
            self.preview_desc_lbl.configure(text=f"Forhåndsvisning feilet: {exc}")

    def _on_load_custom_image(self) -> None:
        filepath = filedialog.askopenfilename(
            title="Velg et bilde for JPEG-1 + Golin-Rote eksperiment",
            filetypes=[("Bilder", "*.png *.jpg *.jpeg *.bmp *.tiff *.webp"), ("Alle filer", "*.*")],
        )
        if not filepath:
            return
        try:
            arr, fname = load_custom_image(filepath, max_size=384)
            self.custom_image = (fname, arr)
            self.custom_lbl.config(text=f"Lastet: {fname} ({arr.shape[1]}×{arr.shape[0]} px)")
            self.custom_chk.config(state=tk.NORMAL)
            self.custom_check_var.set(True)

            vals = [f"{s.key} — {s.name}" for s in COLOR_CONTEXT_SPECS]
            vals.append(f"__custom__ — Eget bilde ({fname})")
            self.single_ctx_combo["values"] = vals
            self.single_ctx_combo.current(len(vals) - 1)
            self._update_sidebar_preview()
            self.status_var.set(f"Lastet inn eget bilde: {fname}")
        except Exception as exc:
            messagebox.showerror("Kunne ikke laste bilde", str(exc))

    def _on_result_row_double_click(self, _event: tk.Event) -> None:
        sel = self.res_tree.selection()
        if not sel:
            return
        idx = self.res_tree.index(sel[0])
        if idx < 0 or idx >= len(self.experiment_rows):
            return
        row = self.experiment_rows[idx]

        # Sett vekter, fargemodus og aktiv scene til valgt rad og kjør enkeltvisning
        self.w0_var.set(str(int(row.w0) if abs(row.w0 - round(row.w0)) < 1e-9 else row.w0))
        self.w1_var.set(str(int(row.w1) if abs(row.w1 - round(row.w1)) < 1e-9 else row.w1))
        self.color_mode_var.set(row.color_mode)
        vals = list(self.single_ctx_combo["values"])
        for i, v in enumerate(vals):
            if v.startswith(f"{row.context_key} — "):
                self.single_ctx_combo.current(i)
                self._update_sidebar_preview()
                break
        self._on_run_single(silent=True)
        self.notebook.select(3)  # Hopp direkte til Bilde & JPEG-1 Pipeline

    def _initial_startup_run(self) -> None:
        self._on_run_single(silent=True)
        self._on_run_sweep()

    def _set_busy(self, busy: bool) -> None:
        self.is_running = busy
        state = tk.DISABLED if busy else tk.NORMAL
        self.btn_run_sweep.config(state=state)
        self.btn_run_single.config(state=state)

    def _on_run_single(self, silent: bool = False) -> None:
        if self.is_running:
            return
        try:
            w0 = float(self.w0_var.get().replace(",", "."))
            w1 = float(self.w1_var.get().replace(",", "."))
            if w0 <= 0 or w1 <= 0:
                raise ValueError("w0 og w1 må være større enn 0.")
        except ValueError as exc:
            if not silent:
                messagebox.showerror("Ugyldig vekting", str(exc))
            return

        quality = int(self.quality_var.get())
        color_mode = self.color_mode_var.get()
        img, label, _ = self._get_selected_single_image(for_preview=False)

        self.status_var.set(f"Kjører JPEG-1 + Golin-Rote DP på «{label}» (vekt {format_weight_label(w0, w1)})...")
        self.root.update_idletasks()

        res = compress_and_decompress_jpeg_golin_rote(
            rgb_image=img,
            w0=w0,
            w1=w1,
            quality=quality,
            color_mode=color_mode,
        )
        self.last_single_result = res
        self.last_single_image = img
        self.last_single_label = label

        self._draw_reconstruction_tab()
        self._update_codebook_selector()
        self._populate_codebook_tree()
        self.status_var.set(
            f"Enkeltkjøring ferdig: {label} | CR={res.compression_ratio:.2f}x | "
            f"PSNR={res.psnr_db:.2f} dB | 0-biter={res.prefix_zero_ratio_pct:.1f}%"
        )

    def _on_run_sweep(self) -> None:
        if self.is_running:
            return
        try:
            weight_pairs = parse_weight_pairs(self.weight_list_var.get())
        except ValueError as exc:
            messagebox.showerror("Ugyldige vektpar", str(exc))
            return

        sweep_type = self.sweep_type_var.get()
        quality = int(self.quality_var.get())
        color_mode = self.color_mode_var.get()
        img_size = int(self.image_size_var.get())

        if sweep_type == "scenes":
            selected_keys = [k for k, v in self.ctx_check_vars.items() if v.get()]
            if self.custom_check_var.get() and self.custom_image is not None:
                selected_keys.append("__custom__")
            if not selected_keys:
                messagebox.showwarning("Ingen fargekontekst valgt", "Velg minst én fargekontekst for sveipet.")
                return
        else:
            single_img, single_lbl, _ = self._get_selected_single_image(for_preview=False)

        self._set_busy(True)
        self.progress["value"] = 0

        def progress_cb(done: int, total: int, msg: str) -> None:
            pct = (done / max(1, total)) * 100.0
            self.root.after(0, lambda: self._update_progress(pct, msg))

        def worker() -> None:
            try:
                if sweep_type == "scenes":
                    rows = run_context_weight_sweep(
                        context_keys=selected_keys,
                        weight_pairs=weight_pairs,
                        quality=quality,
                        color_mode=color_mode,
                        image_size=img_size,
                        custom_image=self.custom_image,
                        progress_cb=progress_cb,
                    )
                else:
                    rows = run_colormode_weight_sweep(
                        image=single_img,
                        image_label=single_lbl,
                        color_modes=COLOR_MODES,
                        weight_pairs=weight_pairs,
                        quality=quality,
                        progress_cb=progress_cb,
                    )
                self.root.after(0, lambda: self._on_sweep_done(rows))
            except Exception as exc:
                self.root.after(0, lambda e=exc: self._on_sweep_error(e))

        threading.Thread(target=worker, daemon=True).start()

    def _update_progress(self, pct: float, msg: str) -> None:
        self.progress["value"] = pct
        self.status_var.set(msg)

    def _on_sweep_error(self, exc: Exception) -> None:
        self._set_busy(False)
        self.status_var.set(f"Feil under kjøring: {exc}")
        messagebox.showerror("Kjørefeil", str(exc))

    def _on_sweep_done(self, rows: List[ExperimentRow]) -> None:
        self.experiment_rows = rows
        self._set_busy(False)
        self.progress["value"] = 100

        ctx_labels = list(dict.fromkeys(r.context_label for r in rows))
        self.channel_ctx_combo["values"] = ctx_labels
        if ctx_labels and self.channel_chart_ctx_var.get() not in ctx_labels:
            self.channel_chart_ctx_var.set(ctx_labels[0])

        self._redraw_all_figures()
        self._populate_results_table()
        self.status_var.set(
            f"Eksperiment ferdig! Beregnet {len(rows)} kombinasjoner. Tips: Dobbeltklikk en rad i tabellen for detaljvisning."
        )

    # ------------------------------------------------------------------
    # Tegning av figurer & KPI-kort
    # ------------------------------------------------------------------
    def _redraw_all_figures(self) -> None:
        self._draw_lines_tab()
        self._draw_heatmap_tab()
        self._draw_bits_and_channels_tab()
        self._draw_reconstruction_tab()

    def _draw_lines_tab(self) -> None:
        render_lines_figure(self.fig_lines, self.experiment_rows, theme_key=self.theme_key)
        self.canvas_lines.draw()

    def _draw_heatmap_tab(self) -> None:
        render_heatmap_figure(
            self.fig_heatmap,
            self.experiment_rows,
            chosen_metric_label=self.heatmap_metric_var.get(),
            theme_key=self.theme_key,
        )
        self.canvas_heatmap.draw()

    def _draw_bits_and_channels_tab(self) -> None:
        render_bits_channels_figure(
            self.fig_bits,
            self.experiment_rows,
            selected_ctx_label=self.channel_chart_ctx_var.get(),
            theme_key=self.theme_key,
        )
        self.canvas_bits.draw()

    def _draw_reconstruction_tab(self) -> None:
        res = self.last_single_result
        orig = self.last_single_image
        t = THEMES[self.theme_key]

        if res is not None:
            w_lbl = format_weight_label(*res.weights)
            short_lbl = self.last_single_label if len(self.last_single_label) <= 24 else self.last_single_label[:21] + "..."
            self._kpi_cards["context"][2].configure(text=f"{short_lbl} ({res.color_mode}, Q={res.quality})")
            self._kpi_cards["cr"][2].configure(text=f"{res.compression_ratio:.2f}x  (vekt {w_lbl})")
            self._kpi_cards["huff"][2].configure(
                text=f"{res.huffman_compression_ratio:.2f}x  ({res.cr_delta_vs_huffman_pct:+.2f}%)"
            )
            self._kpi_cards["bpp"][2].configure(text=f"{res.bpp:.3f} bpp  (Huff: {res.huffman_bpp:.3f})")
            self._kpi_cards["zeros"][2].configure(text=f"{res.prefix_zero_ratio_pct:.1f}% '0'-biter")
            sav_fg = t["ok_fg"] if res.weighted_cost_saving_pct >= 0 else t["warn_fg"]
            self._kpi_cards["saving"][2].configure(text=f"{res.weighted_cost_saving_pct:+.2f}%", fg=sav_fg)
            self._kpi_cards["psnr"][2].configure(text=f"{res.psnr_db:.2f} dB  (MSE {res.mse:.1f})")
            rt_txt = "OK (100% tapsfri)" if res.exact_entropy_roundtrip else "FEIL"
            rt_fg = t["ok_fg"] if res.exact_entropy_roundtrip else t["err_fg"]
            self._kpi_cards["roundtrip"][2].configure(text=rt_txt, fg=rt_fg)

        render_reconstruction_figure(self.fig_recon, orig, res, theme_key=self.theme_key)
        self.canvas_recon.draw()

    def _update_codebook_selector(self) -> None:
        res = self.last_single_result
        if res is None:
            return
        options: List[str] = []
        for ch_name in res.channels:
            options.append(f"{ch_name} - AC")
            options.append(f"{ch_name} - DC")
        self.cb_stream_combo["values"] = options
        if options and self.codebook_stream_var.get() not in options:
            self.codebook_stream_var.set(options[0])

    def _populate_codebook_tree(self) -> None:
        for item in self.cb_tree.get_children():
            self.cb_tree.delete(item)
        res = self.last_single_result
        if res is None:
            return
        sel = self.codebook_stream_var.get()
        if " - " not in sel:
            return
        ch_name, kind = sel.split(" - ")
        if ch_name not in res.channels:
            return
        ch = res.channels[ch_name]
        gr_cb = ch.ac_codebook if kind == "AC" else ch.dc_codebook
        huff_cb = ch.ac_huffman if kind == "AC" else ch.dc_huffman
        freq = ch.ac_freq if kind == "AC" else ch.dc_freq
        w0, w1 = res.weights

        self.cb_info_lbl.config(
            text=(
                f"{gr_cb.algorithm} | Unike symboler: {len(freq)} | "
                f"DP-tilstander: {gr_cb.states_explored} | "
                f"GR biter: {gr_cb.raw_bit_length} vs Huff: {huff_cb.raw_bit_length}"
            )
        )

        for idx, (sym, cnt) in enumerate(freq.most_common(45)):
            gr_code = gr_cb.codebook[sym]
            hf_code = huff_cb.codebook[sym]
            wcost = gr_code.count("0") * w0 + gr_code.count("1") * w1
            sym_str = "EOB (0,0)" if sym == (0, 0) else ("ZRL (15,0)" if sym == (15, 0) else str(sym))
            tag = "even" if idx % 2 == 0 else "odd"
            self.cb_tree.insert(
                "",
                tk.END,
                values=(sym_str, cnt, gr_code, len(gr_code), f"{wcost:.1f}", hf_code, len(hf_code)),
                tags=(tag,),
            )

    def _populate_results_table(self) -> None:
        for item in self.res_tree.get_children():
            self.res_tree.delete(item)
        photo_keys = {s.key for s in BUNDLED_PHOTO_SPECS}
        for idx, r in enumerate(self.experiment_rows):
            ok_str = (
                "OK / Eksakt"
                if (r.exact_roundtrip and r.all_codebooks_exact)
                else ("OK / Beam" if r.exact_roundtrip else "FEIL")
            )
            is_photo = r.context_key in photo_keys
            tag = ("photo_even" if idx % 2 == 0 else "photo_odd") if is_photo else ("even" if idx % 2 == 0 else "odd")
            self.res_tree.insert(
                "",
                tk.END,
                values=(
                    r.context_label,
                    r.color_mode,
                    r.weight_label,
                    f"{r.compression_ratio:.2f}x",
                    f"{r.huffman_compression_ratio:.2f}x",
                    f"{r.cr_delta_vs_huffman_pct:+.2f}%",
                    f"{r.bpp:.3f}",
                    f"{r.prefix_zero_ratio_pct:.1f}%",
                    f"{r.weighted_cost_saving_pct:+.2f}%",
                    f"{r.psnr_db:.2f}",
                    ok_str,
                ),
                tags=(tag,),
            )

    # ------------------------------------------------------------------
    # Eksport
    # ------------------------------------------------------------------
    def _on_export_csv(self) -> None:
        if not self.experiment_rows:
            messagebox.showinfo("Ingen data", "Kjør et eksperiment først før eksport til CSV.")
            return
        filepath = filedialog.asksaveasfilename(
            title="Eksporter eksperimentresultater til CSV",
            defaultextension=".csv",
            filetypes=[("CSV-fil", "*.csv")],
            initialfile="jpeg_golin_rote_resultater.csv",
        )
        if not filepath:
            return
        export_rows_to_csv(self.experiment_rows, filepath)
        self.status_var.set(f"Eksporterte {len(self.experiment_rows)} rader til {filepath}")

    def _on_export_png(self) -> None:
        tab_idx = self.notebook.index(self.notebook.select())
        figs = {
            0: ("kompresjonsrate_vs_vekting.png", self.fig_lines),
            1: ("varmekart_kontekst_vekting.png", self.fig_heatmap),
            2: ("bitfordeling_og_kanaler.png", self.fig_bits),
            3: ("jpeg_rekonstruksjon.png", self.fig_recon),
        }
        if tab_idx not in figs:
            messagebox.showinfo("Ingen graf i denne fanen", "Velg en av graf-fanene (1–4) for å lagre PNG.")
            return
        default_name, fig = figs[tab_idx]
        filepath = filedialog.asksaveasfilename(
            title="Lagre aktiv graf som PNG",
            defaultextension=".png",
            filetypes=[("PNG-bilde", "*.png")],
            initialfile=default_name,
        )
        if not filepath:
            return
        fig.savefig(filepath, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
        self.status_var.set(f"Lagret graf til {filepath}")


def launch_gui() -> None:
    """Starter Tkinter-applikasjonen."""
    root = tk.Tk()
    JpegGolinRoteApp(root)
    root.mainloop()
