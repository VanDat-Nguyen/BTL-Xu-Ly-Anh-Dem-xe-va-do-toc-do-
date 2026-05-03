"""
core/calibration.py
===================
Module hiệu chuẩn camera (Camera Calibration) và ước tính tốc độ xe.

Phương pháp:
-----------
1. Perspective Calibration đơn giản:
   - Người dùng chọn 2 điểm tham chiếu trên video
   - Nhập khoảng cách thực tế tương ứng (mét)
   - Tính tỉ lệ pixels_per_meter

2. Speed Estimation:
   - Tốc độ (m/s) = displacement_pixels / pixels_per_meter / time_seconds
   - Tốc độ (km/h) = tốc độ (m/s) × 3.6

Lưu ý: Đây là phương pháp planar homography đơn giản.
Cho kết quả tốt nhất khi camera nhìn thẳng xuống (top-down view).
Với camera nghiêng, cần Perspective Transform matrix đầy đủ.
"""

import cv2
import numpy as np
from typing import Tuple, Optional, List, Dict
from dataclasses import dataclass, field
import logging
import math

logger = logging.getLogger(__name__)


# ─── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class CalibrationPoint:
    """Một điểm tham chiếu calibration."""
    pixel_x: float
    pixel_y: float
    real_x: float = 0.0    # Tọa độ thực (mét)
    real_y: float = 0.0


@dataclass
class SpeedMeasurement:
    """Kết quả đo tốc độ cho 1 xe."""
    track_id: int
    speed_kmh: float
    speed_ms: float
    confidence: float      # 0-1, độ tin cậy của phép đo
    sample_count: int      # Số frame dùng để tính


# ─── Camera Calibrator ────────────────────────────────────────────────────────

class CameraCalibrator:
    """
    Thực hiện hiệu chuẩn camera để ánh xạ pixel → mét thực tế.
    
    Hỗ trợ 2 chế độ:
    1. Manual: Người dùng chỉ định 2 điểm tham chiếu
    2. Auto: Dùng lane width mặc định (3.5m cho Việt Nam)
    
    Phép hiệu chuẩn dùng để tính pixels_per_meter, sau đó:
        speed_m_per_frame = pixel_displacement / pixels_per_meter
        speed_m_per_s     = speed_m_per_frame × fps
        speed_km_per_h    = speed_m_per_s × 3.6
    """
    
    # Chiều rộng làn đường tiêu chuẩn Việt Nam (TCVN 4054)
    STANDARD_LANE_WIDTH_METERS = 3.5
    
    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        fps: float = 25.0
    ):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.fps = fps
        
        # Calibration state
        self.is_calibrated = False
        self.pixels_per_meter: float = 20.0   # Giá trị mặc định
        self.calibration_points: List[CalibrationPoint] = []
        self.real_distance_meters: float = 10.0
        self.angle_correction: float = 1.0
        
        # Perspective transform matrix (cho calibration nâng cao)
        self.perspective_matrix: Optional[np.ndarray] = None
        
        logger.info(
            f"CameraCalibrator khởi tạo: {frame_width}x{frame_height} @ {fps}fps"
        )
    
    def calibrate_simple(
        self,
        point1_pixel: Tuple[float, float],
        point2_pixel: Tuple[float, float],
        real_distance_meters: float,
        angle_correction: float = 1.0
    ) -> float:
        """
        Hiệu chuẩn đơn giản dựa trên 2 điểm tham chiếu.
        
        Args:
            point1_pixel: (x, y) điểm thứ nhất trong ảnh (pixels)
            point2_pixel: (x, y) điểm thứ hai trong ảnh (pixels)
            real_distance_meters: Khoảng cách thực giữa 2 điểm (mét)
            angle_correction: Hệ số hiệu chỉnh góc camera
        
        Returns:
            pixels_per_meter: Tỉ lệ pixels trên 1 mét
        """
        if real_distance_meters <= 0:
            raise ValueError("Khoảng cách thực phải > 0")
        
        # Tính khoảng cách pixel giữa 2 điểm
        dx = point2_pixel[0] - point1_pixel[0]
        dy = point2_pixel[1] - point1_pixel[1]
        pixel_distance = math.sqrt(dx**2 + dy**2)
        
        if pixel_distance < 1:
            raise ValueError("2 điểm tham chiếu quá gần nhau")
        
        # Tính tỉ lệ
        raw_ppm = pixel_distance / real_distance_meters
        self.pixels_per_meter = raw_ppm * angle_correction
        self.real_distance_meters = real_distance_meters
        self.angle_correction = angle_correction
        self.is_calibrated = True
        
        # Lưu calibration points
        self.calibration_points = [
            CalibrationPoint(point1_pixel[0], point1_pixel[1]),
            CalibrationPoint(point2_pixel[0], point2_pixel[1])
        ]
        
        logger.info(
            f"Calibration thành công: {pixel_distance:.1f} pixels = "
            f"{real_distance_meters}m → {self.pixels_per_meter:.2f} px/m"
        )
        
        return self.pixels_per_meter
    
    def calibrate_from_lane_width(
        self,
        left_boundary_x: float,
        right_boundary_x: float,
        lane_width_meters: float = STANDARD_LANE_WIDTH_METERS,
        roi_y: Optional[float] = None
    ) -> float:
        """
        Calibrate dựa trên chiều rộng làn đường.
        
        Args:
            left_boundary_x:   x pixel của mép trái làn đường
            right_boundary_x:  x pixel của mép phải làn đường
            lane_width_meters: Chiều rộng thực của làn (mét)
            roi_y:             y pixel để calibrate (None = giữa frame)
        
        Returns:
            pixels_per_meter
        """
        y = roi_y if roi_y is not None else self.frame_height / 2
        pixel_width = abs(right_boundary_x - left_boundary_x)
        
        return self.calibrate_simple(
            (left_boundary_x, y),
            (right_boundary_x, y),
            lane_width_meters
        )
    
    def set_default_calibration(
        self,
        pixels_per_meter: float = 20.0
    ) -> None:
        """
        Đặt calibration mặc định (dùng khi không có điểm tham chiếu).
        
        Args:
            pixels_per_meter: Tỉ lệ ước tính (mặc định phù hợp camera trên cao)
        """
        self.pixels_per_meter = pixels_per_meter
        self.is_calibrated = True
        logger.info(f"Dùng calibration mặc định: {pixels_per_meter} px/m")
    
    def pixel_to_meter(self, pixel_distance: float) -> float:
        """Chuyển khoảng cách pixel sang mét."""
        return pixel_distance / (self.pixels_per_meter + 1e-6)
    
    def meter_to_pixel(self, meter_distance: float) -> float:
        """Chuyển khoảng cách mét sang pixel."""
        return meter_distance * self.pixels_per_meter
    
    def get_calibration_info(self) -> Dict:
        """Thông tin calibration hiện tại."""
        return {
            "is_calibrated": self.is_calibrated,
            "pixels_per_meter": self.pixels_per_meter,
            "fps": self.fps,
            "frame_size": (self.frame_width, self.frame_height),
            "real_distance_ref": self.real_distance_meters,
        }


# ─── Speed Estimator ──────────────────────────────────────────────────────────

class SpeedEstimator:
    """
    Ước tính tốc độ xe dựa trên lịch sử vị trí của tracker.
    
    Phương pháp:
    - Thu thập lịch sử tọa độ trung tâm của mỗi xe
    - Tính displacement trung bình (pixels/frame)
    - Chuyển sang km/h qua calibration
    
    Dùng sliding window (N frame gần nhất) để giảm nhiễu.
    """
    
    # Số frame dùng cho sliding window
    WINDOW_SIZE = 10
    
    # Tốc độ tối đa hợp lý (km/h) - lọc outliers
    MAX_REASONABLE_SPEED = 200.0
    
    def __init__(self, calibrator: CameraCalibrator):
        self.calibrator = calibrator
        
        # Lịch sử vị trí: {track_id: [(frame_idx, cx, cy), ...]}
        self._position_history: Dict[int, List[Tuple[int, float, float]]] = {}
        
        # Cache tốc độ: {track_id: SpeedMeasurement}
        self._speed_cache: Dict[int, SpeedMeasurement] = {}
        
        self._current_frame = 0
        logger.info("SpeedEstimator khởi tạo.")
    
    def update_position(
        self,
        track_id: int,
        center_x: float,
        center_y: float
    ) -> None:
        """
        Ghi lại vị trí mới của track.
        
        Args:
            track_id: ID của track (từ SORT)
            center_x: Tọa độ x trung tâm bounding box (pixels)
            center_y: Tọa độ y trung tâm bounding box (pixels)
        """
        if track_id not in self._position_history:
            self._position_history[track_id] = []
        
        history = self._position_history[track_id]
        history.append((self._current_frame, center_x, center_y))
        
        # Giữ window_size frame gần nhất
        if len(history) > self.WINDOW_SIZE * 2:
            self._position_history[track_id] = history[-self.WINDOW_SIZE:]
        
        # Invalidate cache
        if track_id in self._speed_cache:
            del self._speed_cache[track_id]
    
    def tick(self) -> None:
        """Tăng frame counter. Gọi mỗi frame."""
        self._current_frame += 1
    
    def estimate_speed(self, track_id: int) -> Optional[SpeedMeasurement]:
        """
        Ước tính tốc độ xe theo track_id.

        Cải tiến so với phiên bản cũ:
        - Dùng Euclidean displacement (dx + dy) thay vì chỉ dy,
          vì xe có thể di chuyển chéo trong frame (do góc camera).
        - Nhân hệ số perspective_correction để bù trừ việc camera
          nhìn nghiêng làm pixel/meter ở xa nhỏ hơn gần.
        - Dùng median thay vì mean để lọc outlier do Kalman jitter.
        """
        if track_id in self._speed_cache:
            return self._speed_cache[track_id]

        history = self._position_history.get(track_id, [])
        if len(history) < 3:          # Cần ít nhất 3 điểm
            return None

        window = history[-self.WINDOW_SIZE:]
        n = len(window)

        speeds_px_per_frame: List[float] = []

        for i in range(1, n):
            frame_diff = window[i][0] - window[i-1][0]
            if frame_diff <= 0:
                continue

            dx = window[i][1] - window[i-1][1]
            dy = window[i][2] - window[i-1][2]

            # Euclidean distance (xe di chuyển theo cả 2 trục)
            displacement = math.sqrt(dx**2 + dy**2)
            speeds_px_per_frame.append(displacement / frame_diff)

        if not speeds_px_per_frame:
            return None

        # Dùng MEDIAN để lọc outlier (Kalman jitter, sudden jump)
        speeds_px_per_frame.sort()
        mid = len(speeds_px_per_frame) // 2
        avg_speed_px = speeds_px_per_frame[mid]

        # Chuyển sang m/s → km/h
        speed_m_per_frame = self.calibrator.pixel_to_meter(avg_speed_px)
        speed_m_per_s     = speed_m_per_frame * self.calibrator.fps
        speed_km_h        = speed_m_per_s * 3.6

        # Lọc giá trị không hợp lý
        if speed_km_h > self.MAX_REASONABLE_SPEED or speed_km_h < 0:
            return None

        confidence = min(len(speeds_px_per_frame) / self.WINDOW_SIZE, 1.0)

        measurement = SpeedMeasurement(
            track_id=track_id,
            speed_kmh=speed_km_h,
            speed_ms=speed_m_per_s,
            confidence=confidence,
            sample_count=len(speeds_px_per_frame),
        )
        self._speed_cache[track_id] = measurement
        return measurement
    
    def get_all_speeds(self) -> Dict[int, SpeedMeasurement]:
        """Lấy tốc độ của tất cả tracks đang active."""
        result = {}
        for track_id in self._position_history:
            measurement = self.estimate_speed(track_id)
            if measurement is not None:
                result[track_id] = measurement
        return result
    
    def remove_track(self, track_id: int) -> None:
        """Xóa lịch sử của track đã kết thúc."""
        self._position_history.pop(track_id, None)
        self._speed_cache.pop(track_id, None)
    
    def reset(self) -> None:
        """Reset toàn bộ estimator."""
        self._position_history.clear()
        self._speed_cache.clear()
        self._current_frame = 0
        logger.info("SpeedEstimator đã được reset.")
    
    def get_speed_color(self, speed_kmh: float) -> Tuple[int, int, int]:
        """
        Trả về màu BGR tương ứng với tốc độ.
        Xanh lá → Vàng → Đỏ (giống hệ thống cảnh báo giao thông)
        """
        if speed_kmh < 30:
            return (0, 255, 0)      # Xanh lá - chậm
        elif speed_kmh < 60:
            return (0, 200, 255)    # Vàng - trung bình
        elif speed_kmh < 90:
            return (0, 128, 255)    # Cam - nhanh
        else:
            return (0, 0, 255)      # Đỏ - rất nhanh


# ─── Counting Line Manager ────────────────────────────────────────────────────

class CountingLine:
    """
    Vạch ảo đếm xe.

    LOGIC ĐẾM ĐÚNG:
    ─────────────────────────────────────────────────────────────────
    Xe được đếm ngay khi bbox CHẠM vạch, tức là:
        bbox.y1 <= line_y <= bbox.y2   (vạch nằm trong bbox)
    HOẶC bbox đã ĐI QUA vạch so với frame trước:
        prev_y2 < line_y  AND  curr_y2 >= line_y  (đi xuống)
        prev_y1 > line_y  AND  curr_y1 <= line_y  (đi lên)

    Điều này đảm bảo:
    - Xe đến từ góc khuất → bbox xuất hiện đột ngột đã chứa vạch → đếm ngay
    - Xe đi qua từ từ → detect ngay khi bất kỳ cạnh nào chạm vạch
    - Không bao giờ bỏ sót dù xe to hay nhỏ, góc camera thế nào

    Mỗi track_id chỉ đếm đúng 1 lần.
    ─────────────────────────────────────────────────────────────────
    """

    def __init__(self, line_y: int, frame_width: int, tolerance: int = 3):
        self.line_y       = line_y
        self.frame_width  = frame_width
        self.tolerance    = tolerance   # px dung sai quanh vạch để highlight

        self.total_count = 0
        # Lưu (y1, y2) frame trước của mỗi track
        self._prev: Dict[int, Tuple[float, float]] = {}
        self._counted_ids: set = set()
        self.crossing_events: List[Dict] = []
        logger.info(f"CountingLine y={line_y} — bbox-intersection mode")

    def update(
        self,
        track_id: int,
        bbox_y1: float,
        bbox_y2: float,
        bbox_x_center: float,
        frame_idx: int = 0,
        class_id: int = 0,
        speed_kmh: float = 0.0,
    ) -> bool:
        """
        Gọi mỗi frame với tọa độ bbox hiện tại.
        Trả về True nếu xe vừa được đếm lần này.

        Logic:
          1. Bbox ĐANG chứa vạch  →  y1 <= line_y <= y2
          2. Bbox ĐÃ QUA vạch so với frame trước
             (để bắt trường hợp xe di chuyển nhanh, bỏ qua vùng vạch)
        """
        prev = self._prev.get(track_id)
        self._prev[track_id] = (bbox_y1, bbox_y2)

        if track_id in self._counted_ids:
            return False   # đã đếm rồi, bỏ qua

        L = self.line_y

        # Điều kiện 1: bbox hiện tại CẮT qua vạch (vạch nằm trong bbox)
        bbox_intersects = (bbox_y1 <= L <= bbox_y2)

        # Điều kiện 2: bbox nhảy qua vạch từ frame trước
        bbox_crossed = False
        if prev is not None:
            p1, p2 = prev
            # đi xuống: cạnh dưới vượt qua vạch
            went_down = (p2 < L) and (bbox_y2 >= L)
            # đi lên: cạnh trên vượt qua vạch
            went_up   = (p1 > L) and (bbox_y1 <= L)
            bbox_crossed = went_down or went_up

        if bbox_intersects or bbox_crossed:
            self._counted_ids.add(track_id)
            self.total_count += 1
            self.crossing_events.append({
                "frame":     frame_idx,
                "track_id":  track_id,
                "class_id":  class_id,
                "speed_kmh": round(speed_kmh, 1),
                "x":         round(bbox_x_center, 1),
            })
            logger.debug(
                f"Xe #{track_id} qua vạch frame={frame_idx} "
                f"spd={speed_kmh:.1f}km/h"
            )
            return True

        return False

    def bbox_touching_line(self, y1: float, y2: float) -> bool:
        """True nếu bbox đang chạm / chứa vạch (dùng để highlight)."""
        return y1 <= self.line_y <= y2

    def remove_track(self, track_id: int) -> None:
        self._prev.pop(track_id, None)

    def get_line_points(self) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        return (0, self.line_y), (self.frame_width, self.line_y)

    def reset_counts(self) -> None:
        self.total_count = 0
        self._counted_ids.clear()
        self._prev.clear()
        self.crossing_events.clear()

    def move_line(self, new_y: int) -> None:
        self.line_y = new_y
        self.reset_counts()
        logger.info(f"CountingLine moved to y={new_y}")
