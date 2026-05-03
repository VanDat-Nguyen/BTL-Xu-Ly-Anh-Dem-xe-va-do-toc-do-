"""
core/detector.py
================
Module phát hiện xe sử dụng YOLO thông qua OpenCV DNN hoặc Ultralytics.

Hỗ trợ hai backend:
1. Ultralytics YOLOv8 (ưu tiên nếu có)
2. OpenCV DNN với YOLO weights (fallback, không cần GPU)

Lớp VehicleDetector đóng gói hoàn toàn logic inference,
trả về kết quả chuẩn hóa bất kể backend nào được dùng.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
import logging
import os
import urllib.request

from config.settings import YOLOConfig

logger = logging.getLogger(__name__)


# ─── Data class kết quả detection ────────────────────────────────────────────

class Detection:
    """Kết quả detect 1 đối tượng."""
    __slots__ = ['x1', 'y1', 'x2', 'y2', 'confidence', 'class_id', 'class_name']
    
    def __init__(
        self,
        x1: float, y1: float, x2: float, y2: float,
        confidence: float,
        class_id: int,
        class_name: str = ""
    ):
        self.x1 = float(x1)
        self.y1 = float(y1)
        self.x2 = float(x2)
        self.y2 = float(y2)
        self.confidence = float(confidence)
        self.class_id = int(class_id)
        self.class_name = class_name
    
    @property
    def bbox(self) -> np.ndarray:
        """Trả về [x1, y1, x2, y2, confidence]."""
        return np.array([self.x1, self.y1, self.x2, self.y2, self.confidence])
    
    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)
    
    @property
    def width(self) -> float:
        return self.x2 - self.x1
    
    @property
    def height(self) -> float:
        return self.y2 - self.y1
    
    def __repr__(self) -> str:
        return (f"Detection({self.class_name}, conf={self.confidence:.2f}, "
                f"bbox=[{self.x1:.0f},{self.y1:.0f},{self.x2:.0f},{self.y2:.0f}])")


# ─── Backend Ultralytics YOLOv8 ──────────────────────────────────────────────

class UltralyticsBackend:
    """Backend dùng Ultralytics YOLOv8."""
    
    def __init__(self, config: YOLOConfig):
        try:
            from ultralytics import YOLO
            self.model = YOLO(config.model_path)
            self.config = config
            logger.info(f"Ultralytics backend đã tải: {config.model_path}")
        except ImportError:
            raise ImportError("ultralytics chưa được cài đặt. Dùng: pip install ultralytics")
    
    def detect(self, frame: np.ndarray) -> List[Detection]:
        results = self.model(
            frame,
            conf=self.config.confidence_threshold,
            iou=self.config.iou_threshold,
            classes=self.config.vehicle_classes,
            verbose=False
        )
        
        detections = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                name = self.config.class_names.get(cls, f"class_{cls}")
                detections.append(Detection(x1, y1, x2, y2, conf, cls, name))
        
        return detections


# ─── Backend OpenCV DNN (YOLO) ────────────────────────────────────────────────

class OpenCVDNNBackend:
    """
    Backend dùng OpenCV DNN module với YOLO weights.
    Không cần GPU, chạy được trên mọi máy.
    
    Tải file weights từ: https://github.com/ultralytics/assets/releases
    hoặc dùng YOLOv3 từ pjreddie.com
    """
    
    # URL tải weights YOLOv3 (nhẹ, phổ biến)
    WEIGHTS_URL = "https://pjreddie.com/media/files/yolov3-tiny.weights"
    CONFIG_URL  = "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3-tiny.cfg"
    NAMES_URL   = "https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names"
    
    def __init__(self, config: YOLOConfig):
        self.config = config
        self.net: Optional[cv2.dnn.Net] = None
        self.output_layer_names: List[str] = []
        self.class_names_all: List[str] = []
        self._load_model()
    
    def _download_file(self, url: str, path: str) -> None:
        """Tải file nếu chưa tồn tại."""
        if os.path.exists(path):
            return
        logger.info(f"Đang tải {os.path.basename(path)}...")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        def reporthook(count, block_size, total_size):
            if total_size > 0:
                percent = min(count * block_size * 100 / total_size, 100)
                print(f"\r  Tiến độ: {percent:.1f}%", end="", flush=True)
        
        urllib.request.urlretrieve(url, path, reporthook)
        print()  # Xuống dòng sau progress bar
    
    def _load_model(self) -> None:
        """Tải YOLO model vào OpenCV DNN."""
        model_dir = "models"
        weights_path = os.path.join(model_dir, "yolov3-tiny.weights")
        config_path  = os.path.join(model_dir, "yolov3-tiny.cfg")
        names_path   = os.path.join(model_dir, "coco.names")
        
        try:
            # Tải file nếu chưa có
            self._download_file(self.WEIGHTS_URL, weights_path)
            self._download_file(self.CONFIG_URL,  config_path)
            self._download_file(self.NAMES_URL,   names_path)
            
            # Load COCO class names
            with open(names_path, 'r') as f:
                self.class_names_all = [line.strip() for line in f.readlines()]
            
            # Load model vào OpenCV DNN
            self.net = cv2.dnn.readNetFromDarknet(config_path, weights_path)
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            
            # Lấy tên output layers
            layer_names = self.net.getLayerNames()
            unconnected = self.net.getUnconnectedOutLayers()
            # Xử lý cả 2 format của OpenCV
            if len(unconnected.shape) == 2:
                self.output_layer_names = [layer_names[i[0] - 1] for i in unconnected]
            else:
                self.output_layer_names = [layer_names[i - 1] for i in unconnected]
            
            logger.info("OpenCV DNN backend (YOLOv3-tiny) đã sẵn sàng.")
        
        except Exception as e:
            logger.error(f"Không tải được model: {e}")
            raise
    
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Phát hiện xe trong frame."""
        if self.net is None:
            return []
        
        h, w = frame.shape[:2]
        
        # Tiền xử lý ảnh cho YOLO
        blob = cv2.dnn.blobFromImage(
            frame, 
            scalefactor=1/255.0,
            size=(416, 416),   # YOLOv3-tiny input size
            mean=(0, 0, 0),
            swapRB=True,        # OpenCV dùng BGR, YOLO cần RGB
            crop=False
        )
        
        self.net.setInput(blob)
        
        try:
            outputs = self.net.forward(self.output_layer_names)
        except Exception as e:
            logger.warning(f"YOLO inference lỗi: {e}")
            return []
        
        # Parse output
        boxes, confidences, class_ids = [], [], []
        
        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = int(np.argmax(scores))
                confidence = float(scores[class_id])
                
                # Chỉ giữ xe và đủ confidence
                if (class_id not in self.config.vehicle_classes or 
                        confidence < self.config.confidence_threshold):
                    continue
                
                # YOLO trả về tọa độ tương đối (0-1)
                cx = int(detection[0] * w)
                cy = int(detection[1] * h)
                bw = int(detection[2] * w)
                bh = int(detection[3] * h)
                
                x1 = int(cx - bw / 2)
                y1 = int(cy - bh / 2)
                x2 = int(cx + bw / 2)
                y2 = int(cy + bh / 2)
                
                # Clip về trong frame
                x1 = max(0, x1); y1 = max(0, y1)
                x2 = min(w, x2); y2 = min(h, y2)
                
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2 - x1, y2 - y1])
                    confidences.append(confidence)
                    class_ids.append(class_id)
        
        # Non-Maximum Suppression
        if not boxes:
            return []
        
        indices = cv2.dnn.NMSBoxes(
            boxes, confidences,
            self.config.confidence_threshold,
            self.config.iou_threshold
        )
        
        detections = []
        if len(indices) > 0:
            indices = indices.flatten()
            for i in indices:
                x, y, bw, bh = boxes[i]
                cls = class_ids[i]
                name = (self.class_names_all[cls] 
                        if cls < len(self.class_names_all) 
                        else f"class_{cls}")
                name = self.config.class_names.get(cls, name)
                detections.append(Detection(
                    x, y, x + bw, y + bh,
                    confidences[i], cls, name
                ))
        
        return detections


# ─── VehicleDetector - Lớp chính ─────────────────────────────────────────────

class VehicleDetector:
    """
    Lớp facade cho việc phát hiện xe.
    
    Tự động chọn backend tốt nhất có sẵn:
    1. Ultralytics YOLOv8 (nếu có)
    2. OpenCV DNN với YOLOv3-tiny (fallback)
    
    Cung cấp interface thống nhất bất kể backend nào được dùng.
    """
    
    def __init__(self, config: YOLOConfig):
        self.config = config
        self.backend = self._initialize_backend()
        self._frame_count = 0
        self._total_detections = 0
        logger.info(f"VehicleDetector khởi tạo thành công.")
    
    def _initialize_backend(self):
        """Chọn và khởi tạo backend phù hợp."""
        # Thử Ultralytics trước
        try:
            backend = UltralyticsBackend(self.config)
            logger.info("Sử dụng backend: Ultralytics YOLOv8")
            return backend
        except ImportError:
            logger.info("Ultralytics không có sẵn, dùng OpenCV DNN backend.")
        except Exception as e:
            logger.warning(f"Ultralytics backend lỗi: {e}, thử OpenCV DNN.")
        
        # Fallback sang OpenCV DNN
        try:
            backend = OpenCVDNNBackend(self.config)
            logger.info("Sử dụng backend: OpenCV DNN (YOLOv3-tiny)")
            return backend
        except Exception as e:
            logger.error(f"Không thể khởi tạo bất kỳ backend nào: {e}")
            raise RuntimeError(
                "Không thể tải YOLO model. "
                "Hãy cài đặt ultralytics (pip install ultralytics) "
                "hoặc đảm bảo kết nối internet để tải YOLOv3-tiny."
            )
    
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Phát hiện xe trong frame.
        
        Args:
            frame: Ảnh BGR từ OpenCV
        
        Returns:
            Danh sách Detection objects
        
        Raises:
            ValueError: Nếu frame không hợp lệ
        """
        if frame is None or frame.size == 0:
            raise ValueError("Frame không hợp lệ (None hoặc rỗng)")
        
        if len(frame.shape) != 3 or frame.shape[2] != 3:
            raise ValueError(f"Frame phải là ảnh BGR 3 kênh, nhận được shape: {frame.shape}")
        
        try:
            detections = self.backend.detect(frame)
            self._frame_count += 1
            self._total_detections += len(detections)
            return detections
        
        except Exception as e:
            logger.error(f"Lỗi khi detect frame {self._frame_count}: {e}")
            return []  # Trả về rỗng thay vì crash
    
    def get_stats(self) -> Dict[str, float]:
        """Thống kê hiệu suất detector."""
        avg = (self._total_detections / self._frame_count 
               if self._frame_count > 0 else 0)
        return {
            "frames_processed": self._frame_count,
            "total_detections": self._total_detections,
            "avg_detections_per_frame": avg
        }
    
    def detections_to_array(self, detections: List[Detection]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Chuyển danh sách Detection thành numpy arrays cho SORT.
        
        Returns:
            bboxes: (N, 5) - [x1, y1, x2, y2, confidence]
            class_ids: (N,) - class ID
        """
        if not detections:
            return np.empty((0, 5)), np.empty((0,), dtype=int)
        
        bboxes = np.array([d.bbox for d in detections])
        class_ids = np.array([d.class_id for d in detections], dtype=int)
        return bboxes, class_ids
