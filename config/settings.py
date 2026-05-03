"""
config/settings.py
==================
Cấu hình toàn bộ hệ thống Traffic Counter.
Tập trung tất cả hằng số và tham số cấu hình tại đây.
"""

from dataclasses import dataclass, field
from typing import Tuple, List


# ─── Cấu hình YOLO ────────────────────────────────────────────────────────────

@dataclass
class YOLOConfig:
    """Cấu hình mô hình YOLO."""
    model_path: str = "yolov8n.pt"          # YOLOv8 nano (nhỏ gọn, nhanh)
    confidence_threshold: float = 0.4        # Ngưỡng confidence tối thiểu
    iou_threshold: float = 0.45             # Ngưỡng IoU cho NMS
    # ID lớp xe cần phát hiện (COCO dataset)
    # 2=car, 3=motorcycle, 5=bus, 7=truck
    vehicle_classes: List[int] = field(
        default_factory=lambda: [2, 3, 5, 7]
    )
    class_names: dict = field(default_factory=lambda: {
        2: "Car",
        3: "Motorcycle",
        5: "Bus",
        7: "Truck"
    })
    input_size: int = 640                   # Kích thước ảnh đầu vào YOLO


# ─── Cấu hình SORT Tracker ───────────────────────────────────────────────────

@dataclass
class SORTConfig:
    """Cấu hình SORT tracker (Kalman Filter + Hungarian Algorithm)."""
    max_age: int = 30           # Số frame tối đa giữ track không có detection
    min_hits: int = 3           # Số lần detect tối thiểu trước khi hiển thị
    iou_threshold: float = 0.3  # IoU tối thiểu để match detection với track


# ─── Cấu hình Camera Calibration ─────────────────────────────────────────────

@dataclass
class CalibrationConfig:
    """
    Cấu hình hiệu chuẩn camera để ước tính tốc độ.
    
    Nguyên lý: Biết khoảng cách thực tế (meters) ứng với bao nhiêu pixel
    trong video → tính pixels_per_meter → ước tính tốc độ.
    
    Phương pháp đơn giản: Perspective calibration
    - Đặt 2 điểm tham chiếu trên đường
    - Nhập khoảng cách thực tế giữa 2 điểm đó
    """
    # Khoảng cách thực giữa 2 vạch kẻ đường (mét)
    real_distance_meters: float = 10.0
    
    # Tỉ lệ pixel/meter (sẽ được tính từ calibration)
    # Giá trị mặc định cho camera góc nhìn từ cao điển hình
    pixels_per_meter: float = 20.0
    
    # FPS của video (dùng để tính tốc độ)
    video_fps: float = 25.0
    
    # Hệ số hiệu chỉnh góc camera (perspective correction)
    # 1.0 = camera thẳng đứng, >1.0 = camera nghiêng
    angle_correction_factor: float = 1.0


# ─── Cấu hình Vạch đếm (Counting Line) ──────────────────────────────────────

@dataclass
class CountingLineConfig:
    """Cấu hình vạch ảo để đếm xe."""
    # Vị trí vạch theo phần trăm chiều cao frame (0.0 - 1.0)
    line_position_ratio: float = 0.5
    
    # Màu vạch (BGR format)
    line_color_normal: Tuple[int, int, int] = (0, 255, 255)    # Vàng
    line_color_triggered: Tuple[int, int, int] = (0, 0, 255)   # Đỏ
    line_thickness: int = 3
    
    # Vùng tolerance để xác định xe đã qua vạch (pixels)
    crossing_tolerance: int = 5


# ─── Cấu hình Giao diện (UI) ─────────────────────────────────────────────────

@dataclass
class UIConfig:
    """Cấu hình giao diện người dùng."""
    window_title: str = "🚗 Traffic Flow Counter & Speed Estimator"
    window_width: int = 1280
    window_height: int = 800
    
    # Kích thước panel video
    video_panel_width: int = 900
    video_panel_height: int = 600
    
    # Màu sắc giao diện
    bg_color: str = "#1a1a2e"           # Nền tối
    panel_color: str = "#16213e"        # Panel
    accent_color: str = "#0f3460"       # Accent
    highlight_color: str = "#e94560"    # Highlight
    text_color: str = "#ffffff"
    
    # Màu bounding box theo loại xe (BGR)
    bbox_colors: dict = field(default_factory=lambda: {
        2: (0, 255, 0),     # Car: Xanh lá
        3: (255, 165, 0),   # Motorcycle: Cam
        5: (255, 0, 255),   # Bus: Tím
        7: (0, 165, 255),   # Truck: Cam đậm
    })


# ─── Cấu hình Logging & Export ───────────────────────────────────────────────

@dataclass
class LoggingConfig:
    """Cấu hình ghi log và xuất dữ liệu."""
    log_directory: str = "logs"
    export_directory: str = "exports"
    
    # Xuất dữ liệu tự động (CSV)
    auto_export_csv: bool = True
    csv_filename_format: str = "traffic_log_{timestamp}.csv"
    
    # Ghi video kết quả
    save_output_video: bool = False
    output_video_codec: str = "mp4v"


# ─── Cấu hình tổng hợp ───────────────────────────────────────────────────────

@dataclass
class AppConfig:
    """Cấu hình tổng hợp toàn ứng dụng."""
    yolo: YOLOConfig = field(default_factory=YOLOConfig)
    sort: SORTConfig = field(default_factory=SORTConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    counting_line: CountingLineConfig = field(default_factory=CountingLineConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


# Instance mặc định dùng toàn app
DEFAULT_CONFIG = AppConfig()
