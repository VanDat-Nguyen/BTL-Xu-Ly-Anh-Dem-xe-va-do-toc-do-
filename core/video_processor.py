"""
core/video_processor.py
=======================
Pipeline xử lý video chính, kết hợp:
  - VehicleDetector (YOLO)
  - SORTTracker (Kalman Filter + Hungarian)
  - CameraCalibrator + SpeedEstimator
  - CountingLine

Đây là trung tâm điều phối (Orchestrator) của toàn bộ hệ thống.
"""

import cv2
import numpy as np
import time
import logging
from typing import Optional, Callable, Dict, List, Tuple, Any
from dataclasses import dataclass, field
from threading import Thread, Event
import queue

from config.settings import AppConfig, DEFAULT_CONFIG
from core.detector import VehicleDetector, Detection
from core.sort_tracker import SORTTracker
from core.calibration import CameraCalibrator, SpeedEstimator, CountingLine

logger = logging.getLogger(__name__)


# ─── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class TrackInfo:
    """Thông tin đầy đủ của 1 track trong frame hiện tại."""
    track_id: int
    bbox: np.ndarray          # [x1, y1, x2, y2]
    class_id: int
    class_name: str
    center: Tuple[float, float]
    speed_kmh: float = 0.0
    speed_confidence: float = 0.0
    is_crossing: bool = False  # Đang ở gần vạch đếm


@dataclass
class FrameResult:
    """Kết quả xử lý 1 frame."""
    frame_idx: int
    timestamp: float
    annotated_frame: np.ndarray
    tracks: List[TrackInfo]
    total_count: int
    fps_processing: float
    vehicle_counts: Dict[str, int] = field(default_factory=dict)


@dataclass
class ProcessingStats:
    """Thống kê xử lý toàn bộ video."""
    total_frames: int = 0
    processed_frames: int = 0
    total_vehicles: int = 0
    processing_time: float = 0.0
    avg_fps: float = 0.0
    vehicle_type_counts: Dict[str, int] = field(default_factory=dict)
    speed_records: List[Dict] = field(default_factory=list)


# ─── Video Processor ──────────────────────────────────────────────────────────

class VideoProcessor:
    """
    Pipeline xử lý video hoàn chỉnh.
    
    Kiến trúc:
        VideoSource → YOLO Detection → SORT Tracking → 
        Speed Estimation → Line Counting → Frame Annotation → Output
    
    Hỗ trợ:
    - Xử lý đồng bộ (sync) để hiển thị real-time
    - Xử lý bất đồng bộ (async thread) cho UI responsive
    - Callback onFrame để UI cập nhật
    """
    
    def __init__(self, config: AppConfig = DEFAULT_CONFIG):
        self.config = config
        
        # Core components
        self.detector = VehicleDetector(config.yolo)
        self.tracker = SORTTracker(
            max_age=config.sort.max_age,
            min_hits=config.sort.min_hits,
            iou_threshold=config.sort.iou_threshold
        )
        
        # Video source
        self.cap: Optional[cv2.VideoCapture] = None
        self.video_path: str = ""
        self.frame_width = 0
        self.frame_height = 0
        self.video_fps = 25.0
        self.total_frames = 0
        
        # Calibration & Speed
        self.calibrator: Optional[CameraCalibrator] = None
        self.speed_estimator: Optional[SpeedEstimator] = None
        
        # Counting line
        self.counting_line: Optional[CountingLine] = None
        
        # Processing state
        self._is_running = False
        self._is_paused = False
        self._frame_idx = 0
        self._processing_thread: Optional[Thread] = None
        self._stop_event = Event()
        self._pause_event = Event()
        self._pause_event.set()  # Không pause ban đầu
        
        # Lock bảo vệ cap.read() tránh race condition với UI thread
        # (UI thread đọc cap khi seek/preview, processing thread đọc cap liên tục)
        from threading import Lock
        self._cap_lock = Lock()
        
        # FPS tracking
        self._fps_buffer: List[float] = []
        self._last_frame_time = 0.0
        
        # Callbacks
        self.on_frame_ready: Optional[Callable[[FrameResult], None]] = None
        self.on_processing_complete: Optional[Callable[[ProcessingStats], None]] = None
        self.on_error: Optional[Callable[[str], None]] = None
        
        # Statistics
        self.stats = ProcessingStats()
        self.vehicle_type_counts: Dict[str, int] = {}
        
        # Active track IDs (để dọn dẹp speed estimator)
        self._prev_track_ids: set = set()
        
        logger.info("VideoProcessor khởi tạo thành công.")
    
    # ── Video Source Management ──────────────────────────────────────────────
    
    def open_video(self, video_path: str) -> bool:
        """
        Mở file video.
        
        Args:
            video_path: Đường dẫn file video hoặc RTSP URL
        
        Returns:
            True nếu mở thành công
        """
        try:
            if self.cap is not None:
                self.cap.release()
            
            self.cap = cv2.VideoCapture(video_path)
            
            if not self.cap.isOpened():
                raise IOError(f"Không thể mở video: {video_path}")
            
            self.video_path = video_path
            self.frame_width  = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.video_fps    = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Khởi tạo calibration với thông số video thực
            self.calibrator = CameraCalibrator(
                self.frame_width,
                self.frame_height,
                self.video_fps
            )
            self.calibrator.set_default_calibration(
                self.config.calibration.pixels_per_meter
            )
            
            self.speed_estimator = SpeedEstimator(self.calibrator)
            
            # Đặt vạch đếm ở giữa frame mặc định
            line_y = int(
                self.frame_height * 
                self.config.counting_line.line_position_ratio
            )
            self.counting_line = CountingLine(
                line_y, self.frame_width,
                self.config.counting_line.crossing_tolerance
            )
            
            # Reset state
            self._frame_idx = 0
            self.tracker.reset()
            self.vehicle_type_counts = {}
            self.stats = ProcessingStats()
            
            logger.info(
                f"Đã mở video: {video_path} "
                f"({self.frame_width}x{self.frame_height} @ {self.video_fps:.1f}fps, "
                f"{self.total_frames} frames)"
            )
            return True
        
        except Exception as e:
            error_msg = f"Lỗi mở video: {e}"
            logger.error(error_msg)
            if self.on_error:
                self.on_error(error_msg)
            return False
    
    def open_webcam(self, camera_index: int = 0) -> bool:
        """Mở webcam."""
        return self.open_video(camera_index)
    
    # ── Calibration ──────────────────────────────────────────────────────────
    
    def set_calibration(
        self,
        point1: Tuple[float, float],
        point2: Tuple[float, float],
        real_distance_m: float,
        angle_correction: float = 1.0
    ) -> float:
        """
        Thiết lập hiệu chuẩn camera.
        
        Returns:
            pixels_per_meter
        """
        if self.calibrator is None:
            raise RuntimeError("Phải mở video trước khi calibrate.")
        
        ppm = self.calibrator.calibrate_simple(
            point1, point2, real_distance_m, angle_correction
        )
        logger.info(f"Calibration set: {ppm:.2f} px/m")
        return ppm
    
    def set_counting_line(self, line_y: int) -> None:
        """Di chuyển vạch đếm đến vị trí y mới."""
        if self.counting_line is None:
            raise RuntimeError("Phải mở video trước.")
        self.counting_line.move_line(line_y)
    
    # ── Processing ───────────────────────────────────────────────────────────
    
    def process_frame(self, frame: np.ndarray) -> FrameResult:
        """
        Xử lý 1 frame video.
        
        Pipeline:
        1. YOLO detect xe
        2. SORT track xe
        3. Cập nhật speed estimator
        4. Kiểm tra counting line
        5. Vẽ annotations
        
        Args:
            frame: Frame BGR từ OpenCV
        
        Returns:
            FrameResult với frame đã annotate và thống kê
        """
        start_time = time.perf_counter()
        
        # ── 1. Detection ──────────────────────────────────────────────────────
        detections: List[Detection] = self.detector.detect(frame)
        bboxes, class_ids = self.detector.detections_to_array(detections)
        
        # ── 2. Tracking ───────────────────────────────────────────────────────
        tracks = self.tracker.update(bboxes, class_ids)
        # tracks: (N, 6) = [x1, y1, x2, y2, track_id, class_id]
        
        # ── 3. Speed & Counting ───────────────────────────────────────────────
        current_track_ids = set()
        track_infos: List[TrackInfo] = []
        
        if self.speed_estimator:
            self.speed_estimator.tick()

        for track in tracks:
            x1, y1, x2, y2, track_id, class_id = track
            track_id = int(track_id)
            class_id = int(class_id)
            current_track_ids.add(track_id)

            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            # Cập nhật speed estimator bằng tâm bbox
            if self.speed_estimator:
                self.speed_estimator.update_position(track_id, cx, cy)

            # Ước tính tốc độ
            speed_kmh = 0.0
            speed_conf = 0.0
            if self.speed_estimator:
                measurement = self.speed_estimator.estimate_speed(track_id)
                if measurement:
                    speed_kmh = measurement.speed_kmh
                    speed_conf = measurement.confidence

            # ── Đếm xe: bbox intersection với vạch ────────────────────────
            is_crossing = False
            if self.counting_line:
                # Highlight nếu bbox đang chạm vạch
                is_crossing = self.counting_line.bbox_touching_line(y1, y2)
                counted = self.counting_line.update(
                    track_id=track_id,
                    bbox_y1=y1,
                    bbox_y2=y2,
                    bbox_x_center=cx,
                    frame_idx=self._frame_idx,
                    class_id=class_id,
                    speed_kmh=speed_kmh,
                )
                if counted:
                    class_name = self.config.yolo.class_names.get(class_id, "Vehicle")
                    self.vehicle_type_counts[class_name] = \
                        self.vehicle_type_counts.get(class_name, 0) + 1
                    self.stats.speed_records.append({
                        "track_id":  track_id,
                        "frame":     self._frame_idx,
                        "speed_kmh": round(speed_kmh, 1),
                        "class":     class_name,
                    })

            class_name = self.config.yolo.class_names.get(class_id, "Vehicle")
            track_infos.append(TrackInfo(
                track_id=track_id,
                bbox=np.array([x1, y1, x2, y2]),
                class_id=class_id,
                class_name=class_name,
                center=(cx, cy),
                speed_kmh=speed_kmh,
                speed_confidence=speed_conf,
                is_crossing=is_crossing,
            ))
        
        # Dọn dẹp tracks đã mất
        lost_tracks = self._prev_track_ids - current_track_ids
        for tid in lost_tracks:
            if self.speed_estimator:
                self.speed_estimator.remove_track(tid)
            if self.counting_line:
                self.counting_line.remove_track(tid)
        self._prev_track_ids = current_track_ids
        
        # ── 4. Annotate Frame ─────────────────────────────────────────────────
        annotated = self._annotate_frame(frame.copy(), track_infos)
        
        # ── FPS calculation ───────────────────────────────────────────────────
        elapsed = time.perf_counter() - start_time
        fps = 1.0 / (elapsed + 1e-6)
        self._fps_buffer.append(fps)
        if len(self._fps_buffer) > 30:
            self._fps_buffer.pop(0)
        avg_fps = float(np.mean(self._fps_buffer))
        
        self._frame_idx += 1
        
        count_total = self.counting_line.total_count if self.counting_line else 0

        return FrameResult(
            frame_idx=self._frame_idx,
            timestamp=self._frame_idx / (self.video_fps or 25.0),
            annotated_frame=annotated,
            tracks=track_infos,
            total_count=count_total,
            fps_processing=avg_fps,
            vehicle_counts=dict(self.vehicle_type_counts)
        )
    
    # ── Frame Annotation ─────────────────────────────────────────────────────
    
    def _annotate_frame(
        self,
        frame: np.ndarray,
        tracks: List[TrackInfo]
    ) -> np.ndarray:
        """Vẽ tất cả annotations lên frame."""
        
        # Vẽ counting line
        self._draw_counting_line(frame)
        
        # Vẽ từng track
        for track in tracks:
            self._draw_track(frame, track)
        
        # Vẽ HUD (stats overlay)
        self._draw_hud(frame, tracks)
        
        return frame
    
    def _draw_counting_line(self, frame: np.ndarray) -> None:
        if self.counting_line is None:
            return
        pt1, pt2 = self.counting_line.get_line_points()
        cv2.line(frame, pt1, pt2, (0, 255, 255), 3)
        total = self.counting_line.total_count
        label = f"  COUNTING LINE  |  Tong xe: {total}  "
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        ly = self.counting_line.line_y
        cv2.rectangle(frame, (0, ly - th - 14), (tw + 4, ly - 4), (0, 0, 0), -1)
        cv2.putText(frame, label, (4, ly - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

    def _draw_track(self, frame: np.ndarray, track: TrackInfo) -> None:
        """Vẽ bbox. Đỏ khi bbox đang CẮT qua vạch đếm."""
        x1, y1, x2, y2 = map(int, track.bbox)
        color = self.config.ui.bbox_colors.get(track.class_id, (0, 255, 0))
        if track.is_crossing:
            color = (0, 0, 255)
        thickness = 3 if track.is_crossing else 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        speed_str = f"{track.speed_kmh:.0f} km/h" if track.speed_kmh > 1 else "---"
        label = f"#{track.track_id} {track.class_name}  {speed_str}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y = max(y1 - 4, th + 6)
        cv2.rectangle(frame, (x1, label_y - th - 4), (x1 + tw + 6, label_y + 2),
                      color, -1)
        cv2.putText(frame, label, (x1 + 3, label_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    
    def _draw_hud(self, frame: np.ndarray, tracks: List[TrackInfo]) -> None:
        """Vẽ HUD thống kê góc trên bên phải."""
        h, w = frame.shape[:2]
        total = self.counting_line.total_count if self.counting_line else 0
        fps   = float(np.mean(self._fps_buffer)) if self._fps_buffer else 0
        speeds = [t.speed_kmh for t in tracks if t.speed_kmh > 1]
        avg_speed = float(np.mean(speeds)) if speeds else 0.0

        lines = [
            f"FPS: {fps:.1f}",
            f"Frame: {self._frame_idx}",
            f"Tracks: {len(tracks)}",
            f"Tong xe: {total}",
            f"Avg Speed: {avg_speed:.1f} km/h",
        ]

        bg_x = w - 210
        bg_h = len(lines) * 22 + 15
        overlay = frame.copy()
        cv2.rectangle(overlay, (bg_x - 5, 5), (w - 5, bg_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        for i, line in enumerate(lines):
            color = (0, 255, 255) if i == 3 else (200, 200, 200)
            cv2.putText(frame, line, (bg_x, 20 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    
    # ── Start/Stop (Threading) ───────────────────────────────────────────────
    
    def start_async(self) -> None:
        """Bắt đầu xử lý trong thread riêng."""
        if self._is_running:
            logger.warning("VideoProcessor đang chạy rồi.")
            return
        if self.cap is None:
            raise RuntimeError("Chưa mở video. Gọi open_video() trước.")
        
        self._stop_event.clear()
        self._pause_event.set()
        self._is_running = True
        self._processing_thread = Thread(
            target=self._processing_loop,
            daemon=True,
            name="VideoProcessingThread"
        )
        self._processing_thread.start()
        logger.info("VideoProcessor bắt đầu xử lý (async).")
    
    def stop(self) -> None:
        """Dừng xử lý."""
        self._stop_event.set()
        self._pause_event.set()  # Bỏ pause nếu đang pause
        self._is_running = False
        if self._processing_thread:
            self._processing_thread.join(timeout=3.0)
        logger.info("VideoProcessor đã dừng.")
    
    def pause(self) -> None:
        """Tạm dừng."""
        self._pause_event.clear()
        self._is_paused = True
    
    def resume(self) -> None:
        """Tiếp tục sau pause."""
        self._pause_event.set()
        self._is_paused = False
    
    def seek(self, frame_idx: int) -> bool:
        """
        Nhảy đến frame cụ thể trong video.
        Dùng _cap_lock để tránh race condition (chỉ gọi khi processing đã pause).
        """
        if self.cap is None or not self.cap.isOpened():
            return False
        with self._cap_lock:
            ok = self.cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))
        if ok:
            self._frame_idx = frame_idx
            self.tracker.reset()
            if self.speed_estimator:
                self.speed_estimator.reset()
            if self.counting_line:
                self.counting_line.reset_counts()
            self._prev_track_ids.clear()
            self._fps_buffer.clear()
            self.vehicle_type_counts.clear()
            logger.info(f"Seek đến frame {frame_idx}")
        return ok

    def fast_process(
        self,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        max_frames: int = 0,
    ) -> ProcessingStats:
        """
        Xử lý TOÀN BỘ video nhanh nhất có thể (không giới hạn FPS).
        Không gọi on_frame_ready để tránh overhead hiển thị.
        Chỉ tính toán detection + tracking + counting + speed.

        Args:
            progress_callback: callback(current_frame, total_frames) gọi mỗi 30 frame.
            max_frames:        Giới hạn số frame (0 = không giới hạn).

        Returns:
            ProcessingStats đầy đủ sau khi xử lý xong.
        """
        if self.cap is None:
            raise RuntimeError("Chưa mở video.")

        # Reset về đầu
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._frame_idx = 0
        self.tracker.reset()
        self.vehicle_type_counts.clear()
        if self.speed_estimator:
            self.speed_estimator.reset()
        if self.counting_line:
            self.counting_line.reset_counts()
        self._prev_track_ids.clear()

        import time as _time
        start = _time.time()
        frame_count = 0
        total = self.total_frames or 0

        # Lưu annotated frame cuối để preview
        last_annotated: Optional[np.ndarray] = None

        try:
            while True:
                if max_frames > 0 and frame_count >= max_frames:
                    break
                ret, frame = self.cap.read()
                if not ret:
                    break

                # Xử lý frame (có annotation để lưu frame cuối)
                result = self.process_frame(frame)
                last_annotated = result.annotated_frame
                frame_count += 1

                # Callback tiến độ mỗi 30 frame
                if progress_callback and frame_count % 30 == 0:
                    progress_callback(frame_count, total)

        except Exception as e:
            logger.error(f"fast_process lỗi tại frame {frame_count}: {e}")

        elapsed = _time.time() - start
        cl = self.counting_line

        stats = ProcessingStats(
            total_frames=total,
            processed_frames=frame_count,
            total_vehicles=cl.total_count if cl else 0,
            processing_time=elapsed,
            avg_fps=frame_count / (elapsed + 1e-6),
            vehicle_type_counts=dict(self.vehicle_type_counts),
            speed_records=self.stats.speed_records.copy(),
        )
        self.stats = stats

        # Lưu frame cuối để UI có thể preview
        self._last_fast_frame = last_annotated

        logger.info(
            f"fast_process hoàn tất: {frame_count} frames / "
            f"{elapsed:.1f}s / {stats.avg_fps:.1f} FPS"
        )
        return stats
    
    def _processing_loop(self) -> None:
        """
        Loop xử lý video chạy trong thread riêng.
        Dùng _cap_lock để bảo vệ cap.read() tránh race condition với UI thread.
        """
        start_time = time.time()
        
        while not self._stop_event.is_set():
            # Chờ nếu đang pause – khi pause, UI thread có thể đọc cap an toàn
            self._pause_event.wait()
            
            if self._stop_event.is_set():
                break
            
            # Lock khi đọc frame để UI thread không chen vào
            with self._cap_lock:
                if self._stop_event.is_set():
                    break
                ret, frame = self.cap.read()
            
            if not ret:
                logger.info("Kết thúc video.")
                break
            
            try:
                result = self.process_frame(frame)
                if self.on_frame_ready:
                    self.on_frame_ready(result)
            except Exception as e:
                logger.error(f"Lỗi xử lý frame {self._frame_idx}: {e}")
                if self.on_error:
                    self.on_error(str(e))
        
        # Hoàn tất
        elapsed = time.time() - start_time
        self.stats.total_frames = self.total_frames
        self.stats.processed_frames = self._frame_idx
        self.stats.processing_time = elapsed
        self.stats.avg_fps = self._frame_idx / (elapsed + 1e-6)
        self.stats.total_vehicles = (
            self.counting_line.total_count if self.counting_line else 0
        )
        self.stats.vehicle_type_counts = dict(self.vehicle_type_counts)
        self._is_running = False
        
        if self.on_processing_complete:
            self.on_processing_complete(self.stats)
    
    # ── Cleanup ──────────────────────────────────────────────────────────────
    
    def release(self) -> None:
        """Giải phóng tài nguyên."""
        self.stop()
        if self.cap:
            self.cap.release()
            self.cap = None
        logger.info("VideoProcessor đã giải phóng tài nguyên.")
    
    def __del__(self):
        try:
            self.release()
        except Exception:
            pass
    
    @property
    def is_running(self) -> bool:
        return self._is_running
    
    @property
    def is_paused(self) -> bool:
        return self._is_paused
    
    @property
    def current_frame_idx(self) -> int:
        return self._frame_idx
    
    @property
    def progress(self) -> float:
        """Tiến độ xử lý (0.0 - 1.0)."""
        if self.total_frames <= 0:
            return 0.0
        return min(self._frame_idx / self.total_frames, 1.0)
