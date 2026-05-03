"""
ui/app.py  –  Traffic Flow Counter  (v3 – Customer Edition)
============================================================
Layout CỐ ĐỊNH, không bị khuất, chuyên nghiệp cho khách hàng.

Cấu trúc cửa sổ (1400 × 860):
┌─────────────────────────────────────────────────────────────────┐
│  HEADER  (title + badge)                                        │
├──────────────────────────────────┬──────────────────────────────┤
│                                  │  PANEL phải – 320px cố định │
│   VIDEO  (expand)                │  [Stat cards to hơn]        │
│                                  │  [Controls]                 │
│   + counting line overlay        │  [Calibration]              │
│   + bbox đỏ khi chạm vạch        │  [Vạch đếm slider]          │
├──────────────────────────────────│  [Event log]                │
│   SEEK BAR  +  timecode          │  [Export]                   │
└──────────────────────────────────┴──────────────────────────────┘
│  STATUS BAR                                                     │
└─────────────────────────────────────────────────────────────────┘
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import threading, queue, logging, os, sys
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import DEFAULT_CONFIG
from core.video_processor import VideoProcessor, FrameResult, ProcessingStats
from utils.exporter import DataExporter

logger = logging.getLogger(__name__)

try:
    from PIL import Image, ImageTk
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import cv2, numpy as np
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

# ──────────────────────────────────────────────────────────────────────────────
# Design tokens
# ──────────────────────────────────────────────────────────────────────────────
BG      = "#0d1117"
PANEL   = "#161b22"
CARD    = "#21262d"
BORDER  = "#30363d"
GREEN   = "#2ea043"
BLUE    = "#388bfd"
ORANGE  = "#d29922"
RED     = "#da3633"
CYAN    = "#39d5e5"
WHITE   = "#e6edf3"
GRAY    = "#8b949e"

SIDEBAR_W = 320   # px – cố định, không thay đổi

# Font
def F(size=10, bold=False):
    w = "bold" if bold else "normal"
    return ("Segoe UI", size, w)

def Fm(size=10):  # monospace
    return ("Consolas", size)


# ──────────────────────────────────────────────────────────────────────────────
# Tiny helpers
# ──────────────────────────────────────────────────────────────────────────────

def flat_btn(parent, text, cmd, bg=CARD, fg=WHITE, padx=12, pady=6, **kw):
    """Nút phẳng tối giản."""
    b = tk.Button(parent, text=text, command=cmd, bg=bg, fg=fg,
                  font=F(10), relief="flat", cursor="hand2",
                  activebackground=BORDER, activeforeground=WHITE,
                  padx=padx, pady=pady, **kw)
    b.bind("<Enter>", lambda e: b.config(bg=BORDER))
    b.bind("<Leave>", lambda e: b.config(bg=bg))
    return b


def divider(parent, pady=(8, 2)):
    tk.Frame(parent, height=1, bg=BORDER).pack(fill="x", padx=12, pady=pady)


def section_label(parent, text):
    tk.Label(parent, text=text, font=F(9, bold=True),
             bg=PANEL, fg=GRAY).pack(anchor="w", padx=14, pady=(10, 3))


class BigStat(tk.Frame):
    """Große Stat-Kachel – Zahl + Bezeichnung."""
    def __init__(self, parent, label, color=BLUE, width=90, **kw):
        super().__init__(parent, bg=CARD, width=width, height=76, **kw)
        self.pack_propagate(False)
        self._color = color
        self._sv = tk.StringVar(value="0")
        tk.Label(self, text=label, font=F(8), bg=CARD, fg=GRAY).pack(pady=(8, 0))
        tk.Label(self, textvariable=self._sv, font=("Segoe UI", 24, "bold"),
                 bg=CARD, fg=color).pack()

    def set(self, v): self._sv.set(str(v))


# ──────────────────────────────────────────────────────────────────────────────
# Main App
# ──────────────────────────────────────────────────────────────────────────────

class TrafficApp:
    """Desktop Application – Traffic Flow Counter & Speed Estimator."""

    WIN_W, WIN_H = 1400, 860

    def __init__(self):
        self.config    = DEFAULT_CONFIG
        self.proc      = VideoProcessor(self.config)
        self.exporter  = DataExporter()

        self._q: queue.Queue       = queue.Queue(maxsize=3)
        self._running              = True
        self._last_frame           = None     # np.ndarray để redraw
        self._seeking              = False
        self._was_playing          = False
        self._calib_mode           = False
        self._calib_pts            = []
        self._last_log_event_count = 0        # để chỉ log event mới

        self.root = tk.Tk()
        self._init_window()
        self._build_ui()
        self._bind_processor()

    # ── cửa sổ ───────────────────────────────────────────────────────────────

    def _init_window(self):
        self.root.title("Traffic Flow Counter & Speed Estimator")
        self.root.configure(bg=BG)
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        x  = max(0, (sw - self.WIN_W) // 2)
        y  = max(0, (sh - self.WIN_H) // 2)
        self.root.geometry(f"{self.WIN_W}x{self.WIN_H}+{x}+{y}")
        self.root.resizable(True, True)
        self.root.minsize(1100, 700)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Cấu hình ttk
        s = ttk.Style()
        s.theme_use("clam")
        s.configure("Prog.Horizontal.TProgressbar",
                    troughcolor=CARD, background=BLUE,
                    borderwidth=0, thickness=5)
        s.configure("Seek.Horizontal.TScale", background=PANEL)

    # ── UI ───────────────────────────────────────────────────────────────────

    def _build_ui(self):
        self._build_header()

        # Body – video area + sidebar
        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, minsize=SIDEBAR_W, weight=0)
        body.rowconfigure(0, weight=1)

        self._build_video_col(body)
        self._build_sidebar(body)
        self._build_status_bar()

    # ── header ───────────────────────────────────────────────────────────────

    def _build_header(self):
        h = tk.Frame(self.root, bg=PANEL, height=48)
        h.pack(fill="x")
        h.pack_propagate(False)

        # Logo / title
        tk.Label(h, text="🚗  Traffic Flow Counter & Speed Estimator",
                 font=F(13, bold=True), bg=PANEL, fg=WHITE).pack(
            side="left", padx=16, pady=10)

        # Tech badge
        badge = tk.Frame(h, bg=CARD, padx=10, pady=4)
        badge.pack(side="right", padx=12, pady=8)
        tk.Label(badge, text="YOLOv8  +  SORT  +  OpenCV",
                 font=Fm(9), bg=CARD, fg=GRAY).pack()

    # ── video column ─────────────────────────────────────────────────────────

    def _build_video_col(self, parent):
        col = tk.Frame(parent, bg=BG)
        col.grid(row=0, column=0, sticky="nsew", padx=(6, 3), pady=6)
        col.rowconfigure(0, weight=1)
        col.rowconfigure(1, weight=0)
        col.columnconfigure(0, weight=1)

        # Canvas
        self.canvas = tk.Canvas(col, bg="#000000",
                                highlightthickness=1,
                                highlightbackground=BORDER,
                                cursor="crosshair")
        self.canvas.grid(row=0, column=0, sticky="nsew")

        self._ph = self.canvas.create_text(
            500, 300,
            text="📂   Nhấn  'Mở Video'  hoặc  'Mở Webcam'  để bắt đầu\n\n"
                 "Hỗ trợ:  MP4 · AVI · MOV · MKV · RTSP",
            font=("Segoe UI", 14), fill=GRAY, justify="center")

        # Seek bar
        seek_bg = tk.Frame(col, bg=PANEL, height=40)
        seek_bg.grid(row=1, column=0, sticky="ew")
        seek_bg.pack_propagate(False)

        self._time_lbl = tk.Label(seek_bg, text="0:00 / 0:00",
                                   font=Fm(9), bg=PANEL, fg=GRAY, width=13)
        self._time_lbl.pack(side="right", padx=10)

        self._seek_v = tk.DoubleVar(value=0)
        self._seek = ttk.Scale(seek_bg, from_=0, to=1000,
                                orient="horizontal", variable=self._seek_v,
                                style="Seek.Horizontal.TScale")
        self._seek.pack(fill="x", padx=10, pady=8)
        self._seek.bind("<ButtonPress-1>",   self._seek_press)
        self._seek.bind("<B1-Motion>",       self._seek_drag)
        self._seek.bind("<ButtonRelease-1>", self._seek_release)

        # Canvas events
        self.canvas.bind("<Button-1>",  self._cv_click)
        self.canvas.bind("<Motion>",    self._cv_motion)
        self.canvas.bind("<Configure>", lambda e: self._redraw())

    # ── sidebar ───────────────────────────────────────────────────────────────

    def _build_sidebar(self, parent):
        # Outer frame cố định chiều rộng
        outer = tk.Frame(parent, bg=PANEL, width=SIDEBAR_W)
        outer.grid(row=0, column=1, sticky="nsew", padx=(3, 6), pady=6)
        outer.pack_propagate(False)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(0, weight=1)

        # Scrollable canvas bên trong
        cv = tk.Canvas(outer, bg=PANEL, highlightthickness=0)
        sb = ttk.Scrollbar(outer, orient="vertical", command=cv.yview)
        cv.configure(yscrollcommand=sb.set)

        inner = tk.Frame(cv, bg=PANEL)
        win_id = cv.create_window((0, 0), window=inner, anchor="nw",
                                   width=SIDEBAR_W - 16)
        inner.bind("<Configure>",
                   lambda e: cv.configure(scrollregion=cv.bbox("all")))
        cv.bind("<Configure>",
                lambda e: cv.itemconfig(win_id, width=e.width))

        cv.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        cv.bind("<MouseWheel>",
                lambda e: cv.yview_scroll(-1*(e.delta//120), "units"))
        inner.bind("<MouseWheel>",
                   lambda e: cv.yview_scroll(-1*(e.delta//120), "units"))

        p = inner   # shorthand
        self._build_video_source(p)
        self._build_controls(p)
        self._build_stats(p)
        self._build_calibration(p)
        self._build_line_ctrl(p)
        self._build_log(p)
        self._build_export(p)

    # ─ video source ──────────────────────────────────────────────────────────

    def _build_video_source(self, p):
        section_label(p, "📂  VIDEO SOURCE")

        flat_btn(p, "📂  Mở File Video", self._open_file, bg=BLUE).pack(
            fill="x", padx=12, pady=(2, 3))
        flat_btn(p, "📷  Mở Webcam", self._open_webcam).pack(
            fill="x", padx=12, pady=3)

        self._vid_info = tk.Label(p, text="—  chưa có video",
                                   font=Fm(9), bg=PANEL, fg=GRAY,
                                   justify="left", wraplength=280, anchor="w")
        self._vid_info.pack(fill="x", padx=14, pady=(4, 0))
        divider(p)

    # ─ controls ──────────────────────────────────────────────────────────────

    def _build_controls(self, p):
        section_label(p, "🎮  ĐIỀU KHIỂN")

        row = tk.Frame(p, bg=PANEL)
        row.pack(fill="x", padx=12, pady=(2, 3))

        self.btn_start = flat_btn(row, "▶  Bắt đầu", self._start, bg=GREEN)
        self.btn_start.pack(side="left", expand=True, fill="x", padx=(0, 3))

        self.btn_pause = flat_btn(row, "⏸  Tạm dừng", self._toggle_pause, bg=ORANGE)
        self.btn_pause.pack(side="left", expand=True, fill="x", padx=(3, 0))

        flat_btn(p, "⚡  Phân tích nhanh  (xem kết quả ngay)",
                 self._fast_process, bg=BLUE).pack(fill="x", padx=12, pady=3)

        flat_btn(p, "⏹  Dừng & Reset", self._stop, bg=RED).pack(
            fill="x", padx=12, pady=3)
        divider(p)

    # ─ stats cards ───────────────────────────────────────────────────────────

    def _build_stats(self, p):
        section_label(p, "📊  THỐNG KÊ")

        row = tk.Frame(p, bg=PANEL)
        row.pack(fill="x", padx=12, pady=(2, 6))

        self._s_total = BigStat(row, "TỔNG XE", CYAN)
        self._s_total.pack(side="left", expand=True, fill="x", padx=(0, 3))

        self._s_speed = BigStat(row, "TB km/h", ORANGE)
        self._s_speed.pack(side="left", expand=True, fill="x", padx=3)

        self._s_fps = BigStat(row, "FPS xử lý", GRAY)
        self._s_fps.pack(side="left", expand=True, fill="x", padx=(3, 0))

        self._type_lbl = tk.Label(p, text="Phân loại: —",
                                   font=F(9), bg=PANEL, fg=GRAY,
                                   wraplength=280, justify="left", anchor="w")
        self._type_lbl.pack(fill="x", padx=14, pady=(0, 4))
        divider(p)

    # ─ calibration ───────────────────────────────────────────────────────────

    def _build_calibration(self, p):
        section_label(p, "📐  HIỆU CHUẨN CAMERA")

        prow = tk.Frame(p, bg=PANEL)
        prow.pack(fill="x", padx=12, pady=(2, 3))
        tk.Label(prow, text="Pixels / Meter:", font=F(9),
                 bg=PANEL, fg=GRAY).pack(side="left")
        self._ppm_v = tk.StringVar(value="20.0")
        tk.Entry(prow, textvariable=self._ppm_v, width=8,
                 font=Fm(10), bg=CARD, fg=WHITE,
                 insertbackground=WHITE, relief="flat",
                 highlightthickness=1, highlightcolor=BORDER,
                 highlightbackground=BORDER).pack(side="right")

        flat_btn(p, "🎯  Chọn 2 điểm tham chiếu trên video",
                 self._start_calib).pack(fill="x", padx=12, pady=3)

        self._calib_lbl = tk.Label(p, text="⚠  Dùng giá trị mặc định (chưa calibrate)",
                                    font=F(9), bg=PANEL, fg=ORANGE, wraplength=280)
        self._calib_lbl.pack(fill="x", padx=14, pady=(0, 4))
        divider(p)

    # ─ counting line ─────────────────────────────────────────────────────────

    def _build_line_ctrl(self, p):
        section_label(p, "📏  VỊ TRÍ VẠCH ĐẾM")

        hrow = tk.Frame(p, bg=PANEL)
        hrow.pack(fill="x", padx=12, pady=(2, 0))
        tk.Label(hrow, text="Kéo slider để di chuyển vạch:",
                 font=F(9), bg=PANEL, fg=GRAY).pack(side="left")
        self._line_pct_lbl = tk.Label(hrow, text="50%", font=Fm(9),
                                       bg=PANEL, fg=WHITE)
        self._line_pct_lbl.pack(side="right")

        self._line_v = tk.IntVar(value=50)
        tk.Scale(p, from_=5, to=95, orient="horizontal",
                 variable=self._line_v, command=self._on_line_change,
                 bg=PANEL, fg=WHITE, troughcolor=CARD,
                 highlightthickness=0, showvalue=False,
                 font=F(9)).pack(fill="x", padx=12, pady=(0, 4))
        divider(p)

    # ─ event log ─────────────────────────────────────────────────────────────

    def _build_log(self, p):
        section_label(p, "📋  SỰ KIỆN QUA VẠCH")

        wrap = tk.Frame(p, bg=PANEL)
        wrap.pack(fill="x", padx=12, pady=(2, 4))

        self._log_txt = tk.Text(wrap, height=8,
                                 font=Fm(9), bg=CARD, fg=WHITE,
                                 insertbackground=WHITE, relief="flat",
                                 state="disabled", wrap="word",
                                 padx=6, pady=4)
        ls = ttk.Scrollbar(wrap, command=self._log_txt.yview)
        self._log_txt.configure(yscrollcommand=ls.set)
        self._log_txt.pack(side="left", fill="x", expand=True)
        ls.pack(side="right", fill="y")
        divider(p)

    # ─ export ────────────────────────────────────────────────────────────────

    def _build_export(self, p):
        section_label(p, "💾  XUẤT DỮ LIỆU")

        erow = tk.Frame(p, bg=PANEL)
        erow.pack(fill="x", padx=12, pady=(2, 12))
        flat_btn(erow, "📊  CSV", self._export_csv, bg=CARD).pack(
            side="left", expand=True, fill="x", padx=(0, 3))
        flat_btn(erow, "📄  Báo cáo", self._export_report, bg=CARD).pack(
            side="left", expand=True, fill="x", padx=(3, 0))

    # ── status bar ────────────────────────────────────────────────────────────

    def _build_status_bar(self):
        bar = tk.Frame(self.root, bg=PANEL, height=30)
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)

        self._prog_v = tk.DoubleVar()
        ttk.Progressbar(bar, variable=self._prog_v, maximum=100,
                         style="Prog.Horizontal.TProgressbar").pack(
            fill="x", padx=8, pady=(5, 1))

        info = tk.Frame(bar, bg=PANEL)
        info.pack(fill="x", padx=8)
        self._frame_lbl = tk.Label(info, text="Frame: 0 / 0",
                                    font=Fm(9), bg=PANEL, fg=GRAY)
        self._frame_lbl.pack(side="left")
        self._status_lbl = tk.Label(info, text="Sẵn sàng",
                                     font=F(9), bg=PANEL, fg=GREEN)
        self._status_lbl.pack(side="right")

    # ── processor callbacks ───────────────────────────────────────────────────

    def _bind_processor(self):
        self.proc.on_frame_ready         = self._on_frame
        self.proc.on_processing_complete = self._on_done
        self.proc.on_error = lambda m: self.root.after(
            0, lambda: messagebox.showerror("Lỗi xử lý", m))

    def _on_frame(self, result: FrameResult):
        try:
            if self._q.full():
                self._q.get_nowait()
            self._q.put_nowait(result)
        except queue.Full:
            pass

    def _on_done(self, stats: ProcessingStats):
        self.root.after(0, lambda: self._finish(stats))

    # ── UI loop ───────────────────────────────────────────────────────────────

    def _ui_tick(self):
        if not self._running:
            return
        try:
            r = self._q.get_nowait()
            self._last_frame = r.annotated_frame
            self._show(r.annotated_frame)
            self._update_stats(r)
            if not self._seeking and self.proc.total_frames > 0:
                self._seek_v.set(r.frame_idx / self.proc.total_frames * 1000)
                self._update_timecode(r.frame_idx)
        except queue.Empty:
            pass
        self.root.after(30, self._ui_tick)

    def _show(self, frame):
        if not HAS_CV2 or not HAS_PIL or frame is None:
            return
        try:
            cw = self.canvas.winfo_width()
            ch = self.canvas.winfo_height()
            if cw < 10 or ch < 10:
                return
            h, w = frame.shape[:2]
            scale = min(cw / w, ch / h)
            nw, nh = int(w * scale), int(h * scale)
            resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.canvas.delete("frame")
            ox = (cw - nw) // 2
            oy = (ch - nh) // 2
            self.canvas.create_image(ox, oy, anchor="nw",
                                      image=self._photo, tags="frame")
        except Exception as e:
            logger.debug(f"_show: {e}")

    def _redraw(self):
        if self._last_frame is not None:
            self._show(self._last_frame)

    def _update_stats(self, r: FrameResult):
        self._s_total.set(r.total_count)
        self._s_fps.set(f"{r.fps_processing:.1f}")
        speeds = [t.speed_kmh for t in r.tracks if t.speed_kmh > 1]
        self._s_speed.set(f"{sum(speeds)/len(speeds):.0f}" if speeds else "0")
        if r.vehicle_counts:
            self._type_lbl.config(
                text="Phân loại: " +
                "  ·  ".join(f"{k}: {v}" for k, v in r.vehicle_counts.items()))
        total = self.proc.total_frames or 1
        self._prog_v.set(r.frame_idx / total * 100)
        self._frame_lbl.config(
            text=f"Frame: {r.frame_idx:,} / {self.proc.total_frames:,}")

        # Chỉ log events MỚI
        if self.proc.counting_line:
            evts = self.proc.counting_line.crossing_events
            n = len(evts)
            if n > self._last_log_event_count:
                for e in evts[self._last_log_event_count:]:
                    spd = e.get("speed_kmh", 0)
                    self._log(f"Xe #{e['track_id']}    {spd:.0f} km/h\n")
                self._last_log_event_count = n

    def _update_timecode(self, fidx: int):
        fps = self.proc.video_fps or 25.0
        cur = fidx / fps
        tot = (self.proc.total_frames or 0) / fps
        self._time_lbl.config(text=f"{_ts(cur)} / {_ts(tot)}")

    def _log(self, text: str):
        self._log_txt.config(state="normal")
        self._log_txt.insert("end", text)
        self._log_txt.see("end")
        if int(self._log_txt.index("end-1c").split(".")[0]) > 200:
            self._log_txt.delete("1.0", "20.0")
        self._log_txt.config(state="disabled")

    # ── seek bar ─────────────────────────────────────────────────────────────

    def _seek_press(self, _e):
        """
        Khi bắt đầu kéo seek bar.
        PHẢI pause processing thread NGAY LẬP TỨC để tránh race condition
        với cap.read() ở _seek_release.
        """
        self._seeking = True
        self._was_playing = self.proc.is_running and not self.proc.is_paused
        if self._was_playing:
            self.proc.pause()
            # Đợi một chút để thread xử lý kịp vào trạng thái pause
            # trước khi UI thread có thể đọc cap
            import time
            time.sleep(0.05)

    def _seek_drag(self, _e):
        if self.proc.total_frames > 0:
            fidx = int(self._seek_v.get() / 1000 * self.proc.total_frames)
            self._update_timecode(fidx)

    def _seek_release(self, _e):
        """
        Khi thả seek bar.
        BUG SỬA: Phải đảm bảo processing thread đã dừng/pause TRƯỚC
        khi UI thread gọi cap.read() để preview.
        """
        if self.proc.total_frames <= 0:
            self._seeking = False
            return
        fidx = int(self._seek_v.get() / 1000 * self.proc.total_frames)

        # Đảm bảo processing thread đã pause (đã gọi _seek_press trước đó)
        self.proc.seek(fidx)
        self._update_timecode(fidx)
        self._last_log_event_count = 0

        # Lúc này processing thread đã pause (từ _seek_press) → an toàn đọc cap
        cap = self.proc.cap
        if cap and cap.isOpened():
            try:
                ret, frame = cap.read()
                if ret:
                    self._draw_line_on_preview(frame)
                    self._show(frame)
                    self._last_frame = frame
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(fidx))
            except Exception as e:
                import logging
                logging.getLogger(__name__).warning(f"seek preview lỗi: {e}")

        self._seeking = False
        if self._was_playing:
            self.proc.resume()

    # ── controls ─────────────────────────────────────────────────────────────

    def _open_file(self):
        path = filedialog.askopenfilename(
            title="Chọn file video",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv *.m4v *.flv"),
                ("All files",   "*.*")])
        if path:
            self._load(path)

    def _open_webcam(self):
        idx = simpledialog.askinteger(
            "Webcam", "Nhập index camera (thường là 0):",
            minvalue=0, maxvalue=20, initialvalue=0, parent=self.root)
        if idx is None:
            return
        if self.proc.open_webcam(idx):
            self._vid_info.config(text=f"Webcam index {idx}")
            self._status("✅  Webcam sẵn sàng", GREEN)
        else:
            messagebox.showerror("Lỗi", f"Không mở được webcam {idx}")

    def _load(self, path: str):
        self._status("⏳  Đang tải video...", ORANGE)
        self.root.update()
        if not self.proc.open_video(path):
            messagebox.showerror("Lỗi", f"Không mở được:\n{path}")
            self._status("❌  Lỗi", RED)
            return
        fname = os.path.basename(path)
        self._vid_info.config(
            text=f"📹  {fname}\n"
                 f"{self.proc.frame_width} × {self.proc.frame_height}"
                 f"  @  {self.proc.video_fps:.1f} fps\n"
                 f"{self.proc.total_frames:,} frames")
        self.canvas.delete(self._ph)
        self._seek_v.set(0)
        self._update_timecode(0)
        self._apply_ppm()
        self._preview(0)
        self._last_log_event_count = 0
        self._status("✅  Sẵn sàng", GREEN)

    def _apply_ppm(self):
        try:
            ppm = float(self._ppm_v.get())
            if self.proc.calibrator:
                self.proc.calibrator.set_default_calibration(ppm)
        except ValueError:
            pass

    def _preview(self, fidx: int = 0):
        """
        Đọc và hiển thị 1 frame tĩnh.
        Dùng _cap_lock để tránh race condition với processing thread.
        """
        if self.proc.is_running:
            # Video đang chạy → không đọc cap → vẽ đè lên last_frame
            self._overlay_line_on_last_frame()
            return
        cap = self.proc.cap
        if not cap or not cap.isOpened():
            return
        try:
            # Acquire lock để UI thread độc quyền dùng cap
            with self.proc._cap_lock:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(fidx))
                ret, frame = cap.read()
                if ret:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, float(fidx))
            if ret:
                self._draw_line_on_preview(frame)
                self._show(frame)
                self._last_frame = frame
        except Exception as e:
            logger.warning(f"_preview lỗi: {e}")

    def _overlay_line_on_last_frame(self):
        """Vẽ vạch đếm đè lên _last_frame mà KHÔNG đọc cap."""
        if self._last_frame is None or self.proc.counting_line is None:
            return
        overlay = self._last_frame.copy()
        ly = self.proc.counting_line.line_y
        total = self.proc.counting_line.total_count
        cv2.line(overlay, (0, ly), (overlay.shape[1], ly), (0, 255, 255), 2)
        cv2.putText(overlay,
                    f"  COUNTING LINE  |  Tong xe: {total}  ",
                    (4, max(ly - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 255, 255), 2, cv2.LINE_AA)
        self._show(overlay)

    def _draw_line_on_preview(self, frame):
        if self.proc.counting_line:
            ly = self.proc.counting_line.line_y
            cv2.line(frame, (0, ly), (frame.shape[1], ly), (0, 255, 255), 2)
            cv2.putText(frame, f"  COUNTING LINE  |  Tong xe: {self.proc.counting_line.total_count}  ",
                        (4, max(ly - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

    def _start(self):
        if self.proc.cap is None:
            messagebox.showwarning("⚠", "Chưa mở video!")
            return
        if self.proc.is_running:
            return
        self._apply_ppm()
        self.proc.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._last_log_event_count = 0
        self.proc.start_async()
        self.btn_start.config(state="disabled")
        self._status("▶  Đang xử lý...", BLUE)
        self._ui_tick()

    def _toggle_pause(self):
        if self.proc.is_paused:
            self.proc.resume()
            self.btn_pause.config(text="⏸  Tạm dừng")
            self._status("▶  Tiếp tục...", BLUE)
        else:
            self.proc.pause()
            self.btn_pause.config(text="▶  Tiếp tục")
            self._status("⏸  Đã tạm dừng", ORANGE)

    def _stop(self):
        self.proc.stop()
        self.btn_start.config(state="normal")
        self.btn_pause.config(text="⏸  Tạm dừng")
        self._status("⏹  Đã dừng", GRAY)
        self._seek_v.set(0)
        self._preview(0)

    def _finish(self, stats: ProcessingStats):
        self.btn_start.config(state="normal")
        self._status("✅  Xong", GREEN)

    # ── fast process ─────────────────────────────────────────────────────────

    def _fast_process(self):
        if self.proc.cap is None:
            messagebox.showwarning("⚠", "Chưa mở video!")
            return
        if self.proc.is_running:
            messagebox.showwarning("⚠", "Đang xử lý. Dừng trước.")
            return
        self._apply_ppm()
        self._status("⚡  Đang phân tích...", ORANGE)
        self.btn_fast = None   # prevent double click

        # Progress dialog
        pw = tk.Toplevel(self.root)
        pw.title("Đang phân tích nhanh...")
        pw.resizable(False, False)
        pw.configure(bg=PANEL)
        pw.geometry(f"420x140+{self.root.winfo_x()+490}+{self.root.winfo_y()+360}")
        pw.grab_set()
        pw.lift()

        tk.Label(pw, text="⚡  Phân tích nhanh – không hiển thị video",
                 font=F(11, bold=True), bg=PANEL, fg=WHITE).pack(pady=(18, 8))
        pv = tk.DoubleVar()
        ttk.Progressbar(pw, variable=pv, maximum=100).pack(fill="x", padx=24, pady=4)
        pl = tk.Label(pw, text="Khởi động...", font=Fm(9), bg=PANEL, fg=GRAY)
        pl.pack()

        def _prog(cur, tot):
            pct = cur / tot * 100 if tot > 0 else 0
            self.root.after(0, lambda: pv.set(pct))
            self.root.after(0, lambda: pl.config(
                text=f"Frame  {cur:,} / {tot:,}   ({pct:.0f}%)"))

        def _run():
            stats = self.proc.fast_process(progress_callback=_prog)
            self.root.after(0, lambda: self._fast_done(stats, pw))

        threading.Thread(target=_run, daemon=True).start()

    def _fast_done(self, stats: ProcessingStats, pw):
        try: pw.destroy()
        except: pass

        # Rebuild fast button (was set to None)
        self.btn_fast = None  # already packed, just re-enable via status

        self._status("✅  Hoàn tất", GREEN)
        self._s_total.set(stats.total_vehicles)
        self._s_fps.set(f"{stats.avg_fps:.1f}")

        spds = [r["speed_kmh"] for r in stats.speed_records if r.get("speed_kmh", 0) > 0]
        avg  = sum(spds) / len(spds) if spds else 0
        self._s_speed.set(f"{avg:.0f}")

        if stats.vehicle_type_counts:
            self._type_lbl.config(
                text="Phân loại: " +
                "  ·  ".join(f"{k}: {v}" for k, v in stats.vehicle_type_counts.items()))

        # Preview frame cuối + update seek bar
        last = getattr(self.proc, "_last_fast_frame", None)
        if last is not None:
            self._show(last)
            self._last_frame = last
        self._seek_v.set(1000)
        self._prog_v.set(100)
        self._update_timecode(stats.processed_frames)
        self._frame_lbl.config(
            text=f"Frame: {stats.processed_frames:,} / {stats.total_frames:,}")

        # Log tất cả events
        if self.proc.counting_line:
            for e in self.proc.counting_line.crossing_events:
                self._log(f"Xe #{e['track_id']}    {e['speed_kmh']:.0f} km/h\n")
            self._last_log_event_count = len(
                self.proc.counting_line.crossing_events)

        # Dialog kết quả đầy đủ
        sp_txt = (f"Avg {avg:.1f}  ·  Max {max(spds):.1f}  ·  Min {min(spds):.1f} km/h"
                  if spds else "Không có dữ liệu tốc độ")
        types_txt = "\n".join(
            f"    • {k}: {v}" for k, v in stats.vehicle_type_counts.items()
        ) if stats.vehicle_type_counts else "    Không xác định"
        msg = (
            f"✅   Phân tích hoàn tất!\n\n"
            f"📊   Tổng xe đếm được  :  {stats.total_vehicles}\n"
            f"⚡   Tốc độ             :  {sp_txt}\n"
            f"🚗   Phân loại xe:\n{types_txt}\n\n"
            f"🎞   Frames xử lý      :  {stats.processed_frames:,}\n"
            f"⏱   Thời gian           :  {stats.processing_time:.1f} s\n"
            f"📈   FPS trung bình    :  {stats.avg_fps:.1f}"
        )
        messagebox.showinfo("Kết quả phân tích", msg)

    # ── calibration ───────────────────────────────────────────────────────────

    def _start_calib(self):
        if self.proc.cap is None:
            messagebox.showwarning("⚠", "Cần mở video trước!")
            return
        self._calib_mode = True
        self._calib_pts  = []
        self._calib_lbl.config(
            text="🎯  Click điểm 1 trên video...", fg=ORANGE)
        messagebox.showinfo(
            "Hướng dẫn Calibration",
            "Bước 1:  Click điểm thứ 1 trên đường (vd: vạch sơn kẻ đường)\n"
            "Bước 2:  Click điểm thứ 2 cùng chiều với hướng xe chạy\n"
            "Bước 3:  Nhập khoảng cách thực tế giữa 2 điểm (mét)\n\n"
            "💡  Gợi ý: Vạch đứt trên cao tốc Việt Nam thường cách nhau 6-12m\n"
            "          Làn đường tiêu chuẩn rộng 3.5m (TCVN 4054)")

    def _cv_to_frame(self, cx, cy):
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        fw, fh = self.proc.frame_width, self.proc.frame_height
        if fw == 0 or fh == 0:
            return cx, cy
        s  = min(cw/fw, ch/fh)
        ox = (cw - fw*s) / 2
        oy = (ch - fh*s) / 2
        return (cx-ox)/s, (cy-oy)/s

    def _cv_click(self, event):
        if not self._calib_mode:
            return
        fx, fy = self._cv_to_frame(event.x, event.y)
        self._calib_pts.append((fx, fy))
        r = 5
        self.canvas.create_oval(event.x-r, event.y-r, event.x+r, event.y+r,
                                  fill=RED, outline=WHITE, width=2, tags="cm")
        self.canvas.create_text(event.x+11, event.y, anchor="w",
                                  text=f"P{len(self._calib_pts)}",
                                  fill="yellow", font=F(10, bold=True), tags="cm")
        if len(self._calib_pts) == 1:
            self._calib_lbl.config(text="🎯  Click điểm 2...", fg=ORANGE)
        elif len(self._calib_pts) >= 2:
            dist = simpledialog.askfloat(
                "Khoảng cách thực",
                "Nhập khoảng cách thực tế giữa 2 điểm (mét):",
                minvalue=0.5, maxvalue=500.0, initialvalue=10.0,
                parent=self.root)
            if dist:
                try:
                    ppm = self.proc.set_calibration(
                        self._calib_pts[0], self._calib_pts[1], dist)
                    self._ppm_v.set(f"{ppm:.2f}")
                    self._calib_lbl.config(
                        text=f"✅  Đã calibrate: {ppm:.1f} px/m", fg=GREEN)
                except Exception as e:
                    messagebox.showerror("Lỗi calibration", str(e))
            self._calib_mode = False
            self.canvas.delete("cm")

    def _cv_motion(self, event):
        if not self._calib_mode or not self._calib_pts:
            return
        self.canvas.delete("cl")
        p1 = self._calib_pts[0]
        fw, fh = self.proc.frame_width, self.proc.frame_height
        if fw <= 0:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        s  = min(cw/fw, ch/fh)
        ox = (cw - fw*s) / 2
        oy = (ch - fh*s) / 2
        self.canvas.create_line(p1[0]*s+ox, p1[1]*s+oy, event.x, event.y,
                                 fill="yellow", width=2, dash=(5, 4), tags="cl")

    # ── counting line slider ──────────────────────────────────────────────────

    def _on_line_change(self, val):
        """
        Khi người dùng kéo slider vạch đếm.

        BUG ĐÃ SỬA: Gọi _preview() -> cap.read() trong khi processing thread
        cũng đang gọi cap.read() → libavcodec async_lock assertion crash.

        Giải pháp:
        - Nếu video ĐANG CHẠY: chỉ vẽ đè vạch lên _last_frame có sẵn
          (không chạm đến cap), an toàn hoàn toàn.
        - Nếu video DỪNG: mới đọc cap để preview (an toàn).
        """
        pct = int(val)
        self._line_pct_lbl.config(text=f"{pct}%")
        if not self.proc.counting_line or self.proc.frame_height <= 0:
            return

        new_y = int(pct / 100 * self.proc.frame_height)
        # Cập nhật vị trí vạch trực tiếp (không dùng move_line để tránh reset counts)
        self.proc.counting_line.line_y = new_y
        self._last_log_event_count = 0

        if self.proc.is_running:
            # Video đang chạy → KHÔNG đọc cap → chỉ vẽ đè lên last_frame
            if self._last_frame is not None:
                overlay = self._last_frame.copy()
                h, w = overlay.shape[:2]
                cv2.line(overlay, (0, new_y), (w, new_y), (0, 255, 255), 2)
                total = self.proc.counting_line.total_count
                cv2.putText(
                    overlay,
                    f"  COUNTING LINE  |  Tong xe: {total}  ",
                    (4, max(new_y - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 255, 255), 2, cv2.LINE_AA)
                self._show(overlay)
        else:
            # Video dừng → an toàn để đọc cap
            self._preview(self.proc.current_frame_idx)

    # ── export ────────────────────────────────────────────────────────────────

    def _export_csv(self):
        cl = self.proc.counting_line
        if not cl or not cl.crossing_events:
            messagebox.showwarning("⚠", "Chưa có xe nào qua vạch!")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All", "*.*")])
        if path:
            try:
                self.exporter.export_csv(cl.crossing_events, os.path.basename(path))
                messagebox.showinfo("✅  Thành công", f"Đã lưu:\n{path}")
            except Exception as e:
                messagebox.showerror("Lỗi", str(e))

    def _export_report(self):
        cl = self.proc.counting_line
        if not cl:
            messagebox.showwarning("⚠", "Chưa có dữ liệu!")
            return
        spds = [e["speed_kmh"] for e in cl.crossing_events
                if e.get("speed_kmh", 0) > 0]
        d = {
            "video_path":       self.proc.video_path,
            "total_count":      cl.total_count,
            "count_up":         0, "count_down": 0,
            "vehicle_types":    self.proc.vehicle_type_counts,
            "avg_speed":        sum(spds)/len(spds) if spds else 0,
            "max_speed":        max(spds) if spds else 0,
            "min_speed":        min(spds) if spds else 0,
            "processed_frames": self.proc.current_frame_idx,
            "avg_fps":          self.proc.stats.avg_fps,
            "processing_time":  self.proc.stats.processing_time,
        }
        try:
            fp = self.exporter.export_report_txt(d)
            messagebox.showinfo("✅  Thành công", f"Đã lưu:\n{fp}")
        except Exception as e:
            messagebox.showerror("Lỗi", str(e))

    # ── utils ─────────────────────────────────────────────────────────────────

    def _status(self, msg: str, color: str = WHITE):
        self._status_lbl.config(text=msg, fg=color)

    def _on_close(self):
        if self.proc.is_running:
            if not messagebox.askyesno("Đóng ứng dụng?",
                                        "Video đang xử lý.\nBạn có chắc muốn thoát?"):
                return
        self._running = False
        self.proc.release()
        self.root.destroy()

    def run(self):
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S")
        logger.info("TrafficApp v3 khởi chạy")
        self.root.mainloop()


# ── helpers ───────────────────────────────────────────────────────────────────

def _ts(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 60}:{s % 60:02d}"
