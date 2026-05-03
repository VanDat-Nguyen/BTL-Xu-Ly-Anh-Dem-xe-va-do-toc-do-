"""
core/sort_tracker.py
====================
Cài đặt thuật toán SORT (Simple Online and Realtime Tracking)
từ đầu (không cần thư viện filterpy bên ngoài).

Tham khảo: Bewley et al. (2016) - "Simple Online and Realtime Tracking"
https://arxiv.org/abs/1602.00763

Kiến trúc:
  - KalmanBoxTracker: Theo dõi 1 đối tượng bằng Kalman Filter
  - SORTTracker: Quản lý nhiều track, dùng Hungarian Algorithm để gán
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


# ─── Kalman Filter cho 1 Bounding Box ────────────────────────────────────────

class KalmanBoxTracker:
    """
    Kalman Filter để ước tính trạng thái của 1 bounding box.
    
    State vector (8D):
        [x_center, y_center, area, aspect_ratio,
         dx_center, dy_center, d_area, d_aspect_ratio]
    
    Observation (4D): [x_center, y_center, area, aspect_ratio]
    """
    
    count = 0  # Đếm tổng số tracker đã tạo (dùng để gán ID)
    
    def __init__(self, bbox: np.ndarray):
        """
        Khởi tạo tracker với bounding box đầu tiên.
        
        Args:
            bbox: [x1, y1, x2, y2] - tọa độ bounding box
        """
        # ── Ma trận chuyển trạng thái F (State Transition Matrix) ──
        # x(k) = F * x(k-1)  (mô hình chuyển động đều)
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0  # vị trí += vận tốc * dt (dt=1 frame)
        
        # ── Ma trận quan sát H (Measurement Matrix) ──
        # z = H * x  (chỉ quan sát được 4 thông số đầu)
        self.H = np.zeros((4, 8), dtype=np.float64)
        self.H[:4, :4] = np.eye(4)
        
        # ── Ma trận nhiễu quá trình Q (Process Noise) ──
        self.Q = np.eye(8, dtype=np.float64)
        self.Q[4:, 4:] *= 0.01  # Nhiễu vận tốc nhỏ hơn nhiễu vị trí
        
        # ── Ma trận nhiễu đo R (Measurement Noise) ──
        self.R = np.eye(4, dtype=np.float64)
        self.R[2:, 2:] *= 10.0  # Noise cho area và aspect ratio lớn hơn
        
        # ── Ma trận hiệp phương sai P (Covariance Matrix) ──
        self.P = np.eye(8, dtype=np.float64)
        self.P[4:, 4:] *= 1000.0  # Vận tốc ban đầu không chắc chắn
        
        # ── State vector x ──
        self.x = np.zeros((8, 1), dtype=np.float64)
        measurement = self._bbox_to_z(bbox)
        self.x[:4] = measurement  # Vị trí ban đầu từ measurement
        
        # Metadata
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history: List[np.ndarray] = []
        self.hits = 1
        self.hit_streak = 1
        
        # Lịch sử tọa độ trung tâm để tính tốc độ
        self.center_history: List[Tuple[float, float]] = []
        cx, cy = self._get_center(bbox)
        self.center_history.append((cx, cy))
    
    # ── Chuyển đổi tọa độ ────────────────────────────────────────────────────
    
    @staticmethod
    def _bbox_to_z(bbox: np.ndarray) -> np.ndarray:
        """[x1,y1,x2,y2] → [cx, cy, area, aspect_ratio]"""
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        cx = bbox[0] + w / 2.0
        cy = bbox[1] + h / 2.0
        area = w * h
        aspect = w / (h + 1e-6)
        return np.array([[cx], [cy], [area], [aspect]], dtype=np.float64)
    
    @staticmethod
    def _z_to_bbox(x: np.ndarray) -> np.ndarray:
        """[cx, cy, area, aspect_ratio] → [x1, y1, x2, y2]"""
        cx, cy, area, aspect = x[0, 0], x[1, 0], x[2, 0], x[3, 0]
        w = np.sqrt(np.maximum(area * aspect, 1e-6))
        h = np.sqrt(np.maximum(area / (aspect + 1e-6), 1e-6))
        return np.array([cx - w/2, cy - h/2, cx + w/2, cy + h/2])
    
    @staticmethod
    def _get_center(bbox: np.ndarray) -> Tuple[float, float]:
        return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)
    
    # ── Kalman Predict & Update ───────────────────────────────────────────────
    
    def predict(self) -> np.ndarray:
        """
        Bước dự đoán Kalman Filter.
        x̂(k|k-1) = F * x̂(k-1|k-1)
        P(k|k-1) = F * P(k-1|k-1) * F^T + Q
        """
        # Ngăn area âm
        if self.x[2, 0] + self.x[6, 0] <= 0:
            self.x[6, 0] = 0.0
        
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        
        self.time_since_update += 1
        self.history.append(self._z_to_bbox(self.x))
        return self.history[-1]
    
    def update(self, bbox: np.ndarray) -> None:
        """
        Bước cập nhật Kalman Filter (Measurement Update).
        K = P * H^T * (H * P * H^T + R)^-1  (Kalman Gain)
        x = x + K * (z - H * x)
        P = (I - K * H) * P
        """
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        
        z = self._bbox_to_z(bbox)
        
        # Innovation (sai số đo)
        y = z - self.H @ self.x
        
        # Innovation covariance
        S = self.H @ self.P @ self.H.T + self.R
        
        # Kalman Gain
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        # Cập nhật state
        self.x = self.x + K @ y
        
        # Cập nhật covariance (dạng Joseph form để đảm bảo đối xứng)
        I_KH = np.eye(8) - K @ self.H
        self.P = I_KH @ self.P
        
        # Lưu lịch sử tọa độ trung tâm
        cx, cy = self._get_center(bbox)
        self.center_history.append((cx, cy))
        if len(self.center_history) > 30:  # Giữ 30 frame gần nhất
            self.center_history.pop(0)
    
    def get_state(self) -> np.ndarray:
        """Lấy bounding box hiện tại từ state vector."""
        return self._z_to_bbox(self.x)
    
    def get_velocity_pixels(self) -> float:
        """
        Ước tính vận tốc theo pixels/frame dựa trên lịch sử tọa độ.
        Dùng linear regression trên 5 frame gần nhất.
        """
        if len(self.center_history) < 2:
            return 0.0
        
        # Lấy tối đa 5 frame gần nhất
        history = self.center_history[-5:]
        n = len(history)
        
        # Tính displacement theo y (hướng di chuyển chính)
        displacements = []
        for i in range(1, n):
            dx = history[i][0] - history[i-1][0]
            dy = history[i][1] - history[i-1][1]
            displacements.append(np.sqrt(dx**2 + dy**2))
        
        return float(np.mean(displacements)) if displacements else 0.0


# ─── IoU và Hungarian Assignment ─────────────────────────────────────────────

def compute_iou_matrix(
    detections: np.ndarray,
    trackers: np.ndarray
) -> np.ndarray:
    """
    Tính ma trận IoU giữa tất cả detections và trackers.
    
    Args:
        detections: (N, 4) - N bounding boxes [x1,y1,x2,y2]
        trackers:   (M, 4) - M bounding boxes [x1,y1,x2,y2]
    
    Returns:
        iou_matrix: (N, M) - Ma trận IoU
    """
    if len(detections) == 0 or len(trackers) == 0:
        return np.zeros((len(detections), len(trackers)))
    
    # Vectorized IoU calculation
    det = detections[:, np.newaxis, :]  # (N, 1, 4)
    trk = trackers[np.newaxis, :, :]   # (1, M, 4)
    
    # Intersection
    inter_x1 = np.maximum(det[:, :, 0], trk[:, :, 0])
    inter_y1 = np.maximum(det[:, :, 1], trk[:, :, 1])
    inter_x2 = np.minimum(det[:, :, 2], trk[:, :, 2])
    inter_y2 = np.minimum(det[:, :, 3], trk[:, :, 3])
    
    inter_w = np.maximum(inter_x2 - inter_x1, 0)
    inter_h = np.maximum(inter_y2 - inter_y1, 0)
    inter_area = inter_w * inter_h
    
    # Union
    det_area = (det[:, :, 2] - det[:, :, 0]) * (det[:, :, 3] - det[:, :, 1])
    trk_area = (trk[:, :, 2] - trk[:, :, 0]) * (trk[:, :, 3] - trk[:, :, 1])
    union_area = det_area + trk_area - inter_area
    
    iou = inter_area / (union_area + 1e-6)
    return iou


def hungarian_assignment(
    iou_matrix: np.ndarray,
    iou_threshold: float
) -> Tuple[np.ndarray, List[int], List[int]]:
    """
    Dùng Hungarian Algorithm để gán detections cho trackers.
    
    Returns:
        matched:      (K, 2) - Các cặp [det_idx, trk_idx] đã match
        unmatched_dets: List detection index không được match
        unmatched_trks: List tracker index không được match
    """
    if iou_matrix.size == 0:
        return (
            np.empty((0, 2), dtype=int),
            list(range(iou_matrix.shape[0])),
            list(range(iou_matrix.shape[1]))
        )
    
    # Hungarian Algorithm (tối thiểu hóa cost = tối đa hóa IoU)
    row_ind, col_ind = linear_sum_assignment(-iou_matrix)
    
    # Lọc các match có IoU quá thấp
    matched_pairs = []
    for r, c in zip(row_ind, col_ind):
        if iou_matrix[r, c] >= iou_threshold:
            matched_pairs.append([r, c])
    
    matched = np.array(matched_pairs, dtype=int) if matched_pairs else np.empty((0, 2), dtype=int)
    
    matched_det_indices = set(matched[:, 0].tolist()) if len(matched) > 0 else set()
    matched_trk_indices = set(matched[:, 1].tolist()) if len(matched) > 0 else set()
    
    unmatched_dets = [i for i in range(iou_matrix.shape[0]) if i not in matched_det_indices]
    unmatched_trks = [i for i in range(iou_matrix.shape[1]) if i not in matched_trk_indices]
    
    return matched, unmatched_dets, unmatched_trks


# ─── SORT Tracker chính ───────────────────────────────────────────────────────

class SORTTracker:
    """
    SORT: Simple Online and Realtime Tracking
    
    Workflow mỗi frame:
    1. Predict: Mỗi tracker tự dự đoán vị trí tiếp theo (Kalman predict)
    2. Match: So khớp detections với trackers bằng IoU + Hungarian
    3. Update: Cập nhật trackers đã match với detection mới
    4. Create: Tạo tracker mới cho detection chưa match
    5. Delete: Xóa tracker cũ không được update đủ lâu
    """
    
    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3
    ):
        """
        Args:
            max_age:       Số frame tối đa giữ tracker không có detection
            min_hits:      Số lần detect tối thiểu trước khi output track
            iou_threshold: Ngưỡng IoU để match detection với tracker
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        
        self.trackers: List[KalmanBoxTracker] = []
        self.frame_count = 0
        
        logger.info(
            f"SORTTracker khởi tạo: max_age={max_age}, "
            f"min_hits={min_hits}, iou_thresh={iou_threshold}"
        )
    
    def update(
        self,
        detections: np.ndarray,
        class_ids: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Cập nhật trackers với detections mới.
        
        Args:
            detections: (N, 5) - [x1, y1, x2, y2, confidence]
                        hoặc (N, 4) - [x1, y1, x2, y2]
            class_ids:  (N,) - class ID tương ứng với mỗi detection
        
        Returns:
            tracks: (M, 6) - [x1, y1, x2, y2, track_id, class_id]
                    Chỉ trả về tracks đã được confirmed (hits >= min_hits)
        """
        self.frame_count += 1
        
        # Chuẩn hóa input
        if len(detections) == 0:
            dets = np.empty((0, 4))
        else:
            dets = np.array(detections)[:, :4]
        
        if class_ids is None:
            class_ids = np.zeros(len(dets), dtype=int)
        
        # ── Bước 1: Predict ──────────────────────────────────────────────────
        predicted_boxes = []
        to_delete = []
        for t, tracker in enumerate(self.trackers):
            pred = tracker.predict()
            if np.any(np.isnan(pred)):
                to_delete.append(t)
            else:
                predicted_boxes.append(pred)
        
        # Xóa trackers bị nan
        for idx in reversed(to_delete):
            self.trackers.pop(idx)
        
        trks = np.array(predicted_boxes) if predicted_boxes else np.empty((0, 4))
        
        # ── Bước 2: Match (Hungarian + IoU) ─────────────────────────────────
        iou_matrix = compute_iou_matrix(dets, trks)
        matched, unmatched_dets, unmatched_trks = hungarian_assignment(
            iou_matrix, self.iou_threshold
        )
        
        # ── Bước 3: Update matched trackers ──────────────────────────────────
        for det_idx, trk_idx in matched:
            self.trackers[trk_idx].update(dets[det_idx])
        
        # ── Bước 4: Tạo tracker mới cho unmatched detections ─────────────────
        for det_idx in unmatched_dets:
            tracker = KalmanBoxTracker(dets[det_idx])
            # Gắn class_id vào tracker
            tracker.class_id = int(class_ids[det_idx]) if det_idx < len(class_ids) else 0
            self.trackers.append(tracker)
        
        # ── Bước 5: Xóa trackers cũ ──────────────────────────────────────────
        self.trackers = [
            t for t in self.trackers
            if t.time_since_update <= self.max_age
        ]
        
        # ── Thu thập kết quả ─────────────────────────────────────────────────
        results = []
        for tracker in self.trackers:
            # Chỉ output tracks đã đủ min_hits hoặc đang active
            if (tracker.hits >= self.min_hits or 
                    self.frame_count <= self.min_hits):
                if tracker.time_since_update == 0:  # Chỉ lấy track đang active
                    bbox = tracker.get_state()
                    class_id = getattr(tracker, 'class_id', 0)
                    results.append([
                        bbox[0], bbox[1], bbox[2], bbox[3],
                        tracker.id,
                        class_id
                    ])
        
        return np.array(results) if results else np.empty((0, 6))
    
    def get_tracker_by_id(self, track_id: int) -> Optional[KalmanBoxTracker]:
        """Lấy tracker theo ID."""
        for t in self.trackers:
            if t.id == track_id:
                return t
        return None
    
    def reset(self) -> None:
        """Reset toàn bộ tracker."""
        self.trackers.clear()
        self.frame_count = 0
        KalmanBoxTracker.count = 0
        logger.info("SORTTracker đã được reset.")
