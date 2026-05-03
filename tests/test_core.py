"""
tests/test_core.py
==================
Unit tests cho các module core.
Chạy: python -m pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from core.sort_tracker import KalmanBoxTracker, SORTTracker, compute_iou_matrix, hungarian_assignment
from core.calibration import CameraCalibrator, SpeedEstimator, CountingLine


# ─── Tests: KalmanBoxTracker ──────────────────────────────────────────────────

class TestKalmanBoxTracker:
    
    def test_init(self):
        """Test khởi tạo tracker."""
        bbox = np.array([100, 100, 200, 200])
        tracker = KalmanBoxTracker(bbox)
        assert tracker.hits == 1
        assert tracker.time_since_update == 0
        assert len(tracker.center_history) == 1
    
    def test_predict(self):
        """Test predict không crash."""
        bbox = np.array([100.0, 100.0, 200.0, 200.0])
        tracker = KalmanBoxTracker(bbox)
        pred = tracker.predict()
        assert pred.shape == (4,)
        assert not np.any(np.isnan(pred))
    
    def test_update(self):
        """Test update với measurement mới."""
        bbox = np.array([100.0, 100.0, 200.0, 200.0])
        tracker = KalmanBoxTracker(bbox)
        
        new_bbox = np.array([105.0, 105.0, 205.0, 205.0])
        tracker.update(new_bbox)
        
        assert tracker.hits == 2
        assert tracker.time_since_update == 0
        assert len(tracker.center_history) == 2
    
    def test_get_state(self):
        """Test lấy state hiện tại."""
        bbox = np.array([100.0, 100.0, 200.0, 200.0])
        tracker = KalmanBoxTracker(bbox)
        state = tracker.get_state()
        
        assert state.shape == (4,)
        # x1 < x2 và y1 < y2
        assert state[0] < state[2]
        assert state[1] < state[3]
    
    def test_velocity_estimation(self):
        """Test tính vận tốc sau nhiều update."""
        bbox = np.array([100.0, 100.0, 200.0, 200.0])
        tracker = KalmanBoxTracker(bbox)
        
        # Simulate xe di chuyển 10px mỗi frame
        for i in range(5):
            new_y = 100.0 + (i + 1) * 10
            new_bbox = np.array([100.0, new_y, 200.0, new_y + 100])
            tracker.update(new_bbox)
        
        vel = tracker.get_velocity_pixels()
        assert vel > 0  # Phải có vận tốc dương


# ─── Tests: IoU & Hungarian ──────────────────────────────────────────────────

class TestIoU:
    
    def test_iou_identical_boxes(self):
        """IoU của 2 box giống nhau phải = 1."""
        dets = np.array([[100, 100, 200, 200]])
        trks = np.array([[100, 100, 200, 200]])
        iou = compute_iou_matrix(dets, trks)
        assert abs(iou[0, 0] - 1.0) < 1e-6
    
    def test_iou_no_overlap(self):
        """IoU của 2 box không giao nhau phải = 0."""
        dets = np.array([[0, 0, 100, 100]])
        trks = np.array([[200, 200, 300, 300]])
        iou = compute_iou_matrix(dets, trks)
        assert iou[0, 0] == 0.0
    
    def test_iou_partial_overlap(self):
        """IoU của 2 box giao 1 nửa."""
        dets = np.array([[0, 0, 100, 100]])
        trks = np.array([[50, 0, 150, 100]])
        iou = compute_iou_matrix(dets, trks)
        # Intersection = 50*100=5000, Union = 100*100+100*100-5000=15000
        expected = 5000 / 15000
        assert abs(iou[0, 0] - expected) < 1e-4
    
    def test_iou_empty_inputs(self):
        """Test với input rỗng."""
        dets = np.empty((0, 4))
        trks = np.array([[100, 100, 200, 200]])
        iou = compute_iou_matrix(dets, trks)
        assert iou.shape == (0, 1)
    
    def test_hungarian_basic(self):
        """Test Hungarian assignment cơ bản."""
        iou_matrix = np.array([
            [0.8, 0.1],
            [0.1, 0.9],
        ])
        matched, unmatched_d, unmatched_t = hungarian_assignment(iou_matrix, 0.3)
        assert len(matched) == 2
        assert len(unmatched_d) == 0
        assert len(unmatched_t) == 0
    
    def test_hungarian_low_iou_filtered(self):
        """Test Hungarian lọc match có IoU thấp."""
        iou_matrix = np.array([[0.1]])  # Thấp hơn threshold
        matched, unmatched_d, unmatched_t = hungarian_assignment(iou_matrix, 0.3)
        assert len(matched) == 0
        assert len(unmatched_d) == 1
        assert len(unmatched_t) == 1


# ─── Tests: SORTTracker ──────────────────────────────────────────────────────

class TestSORTTracker:
    
    def setup_method(self):
        """Reset ID counter trước mỗi test."""
        KalmanBoxTracker.count = 0
    
    def test_empty_update(self):
        """Update với không có detection."""
        tracker = SORTTracker()
        result = tracker.update(np.empty((0, 5)))
        assert result.shape == (0, 6) or len(result) == 0
    
    def test_new_track_created(self):
        """Detection mới phải tạo tracker mới."""
        tracker = SORTTracker(min_hits=1)
        dets = np.array([[100, 100, 200, 200, 0.9]])
        
        # Frame 1
        result = tracker.update(dets)
        assert len(tracker.trackers) == 1
    
    def test_track_confirmed_after_min_hits(self):
        """Track chỉ xuất hiện trong output sau min_hits lần."""
        tracker = SORTTracker(min_hits=3, max_age=5)
        dets = np.array([[100.0, 100.0, 200.0, 200.0, 0.9]])
        
        # 3 frame đầu
        for _ in range(3):
            result = tracker.update(dets)
        
        # Sau 3 frame, track phải xuất hiện
        assert len(result) >= 1
    
    def test_track_removed_after_max_age(self):
        """Track bị xóa sau max_age frame không có detection."""
        tracker = SORTTracker(min_hits=1, max_age=3)
        dets = np.array([[100.0, 100.0, 200.0, 200.0, 0.9]])
        
        # Detect 1 lần
        tracker.update(dets)
        
        # Không detect 4 lần (> max_age=3)
        for _ in range(4):
            tracker.update(np.empty((0, 5)))
        
        assert len(tracker.trackers) == 0
    
    def test_multiple_tracks(self):
        """Test với nhiều xe cùng lúc."""
        tracker = SORTTracker(min_hits=1)
        dets = np.array([
            [100, 100, 200, 200, 0.9],
            [300, 300, 400, 400, 0.85],
            [500, 100, 600, 200, 0.8],
        ])
        
        tracker.update(dets)
        assert len(tracker.trackers) == 3
    
    def test_reset(self):
        """Test reset tracker."""
        tracker = SORTTracker(min_hits=1)
        dets = np.array([[100.0, 100.0, 200.0, 200.0, 0.9]])
        tracker.update(dets)
        
        tracker.reset()
        assert len(tracker.trackers) == 0
        assert tracker.frame_count == 0


# ─── Tests: CameraCalibrator ─────────────────────────────────────────────────

class TestCameraCalibrator:
    
    def test_simple_calibration(self):
        """Test calibration đơn giản."""
        cal = CameraCalibrator(1280, 720, 25.0)
        ppm = cal.calibrate_simple(
            (100, 360), (300, 360),  # 200 pixels
            10.0                      # = 10 mét
        )
        assert abs(ppm - 20.0) < 0.1  # 200px / 10m = 20 px/m
    
    def test_pixel_to_meter(self):
        """Test chuyển đổi đơn vị."""
        cal = CameraCalibrator(1280, 720, 25.0)
        cal.set_default_calibration(20.0)  # 20 px/m
        
        meters = cal.pixel_to_meter(100)
        assert abs(meters - 5.0) < 0.01  # 100px / 20 = 5m
    
    def test_meter_to_pixel(self):
        """Test chuyển đổi ngược."""
        cal = CameraCalibrator(1280, 720, 25.0)
        cal.set_default_calibration(20.0)
        
        pixels = cal.meter_to_pixel(5.0)
        assert abs(pixels - 100.0) < 0.01
    
    def test_invalid_calibration(self):
        """Test với input không hợp lệ."""
        cal = CameraCalibrator(1280, 720, 25.0)
        
        with pytest.raises((ValueError, Exception)):
            cal.calibrate_simple((100, 100), (100, 100), 10.0)  # 2 điểm trùng nhau
        
        with pytest.raises((ValueError, Exception)):
            cal.calibrate_simple((100, 100), (200, 100), -5.0)  # Khoảng cách âm


# ─── Tests: SpeedEstimator ───────────────────────────────────────────────────

class TestSpeedEstimator:
    
    def setup_method(self):
        self.cal = CameraCalibrator(1280, 720, 25.0)
        self.cal.set_default_calibration(20.0)  # 20 px/m
        self.estimator = SpeedEstimator(self.cal)
    
    def test_no_speed_with_single_point(self):
        """Không đủ dữ liệu = không có speed."""
        self.estimator.update_position(1, 100, 100)
        result = self.estimator.estimate_speed(1)
        assert result is None
    
    def test_speed_calculation(self):
        """Test tính tốc độ cơ bản."""
        # Xe di chuyển 20 pixels/frame theo trục y
        # ppm = 20, fps = 25
        # => speed = 20px/frame / 20px/m * 25fps = 25 m/s = 90 km/h
        
        for i in range(10):
            self.estimator.update_position(1, 100, float(i * 20))
            self.estimator.tick()
        
        result = self.estimator.estimate_speed(1)
        assert result is not None
        assert result.speed_kmh > 0
        # Kiểm tra trong khoảng hợp lý (không nhất thiết chính xác 90)
        assert 0 < result.speed_kmh < 200
    
    def test_speed_color(self):
        """Test màu tốc độ."""
        cal = self.cal
        est = SpeedEstimator(cal)
        
        green = est.get_speed_color(20)   # < 30 km/h
        yellow = est.get_speed_color(45)  # 30-60 km/h
        red = est.get_speed_color(100)    # > 90 km/h
        
        # Xanh lá: G channel cao nhất
        assert green[1] > green[0] and green[1] > green[2]
        # Đỏ: R channel cao nhất (BGR: [0]=B, [1]=G, [2]=R)
        assert red[2] > red[0] and red[2] > red[1]
    
    def test_remove_track(self):
        """Test xóa track."""
        self.estimator.update_position(1, 100, 100)
        self.estimator.update_position(1, 100, 120)
        self.estimator.remove_track(1)
        
        result = self.estimator.estimate_speed(1)
        assert result is None
    
    def test_reset(self):
        """Test reset estimator."""
        for i in range(5):
            self.estimator.update_position(1, 100, float(i * 10))
        
        self.estimator.reset()
        result = self.estimator.estimate_speed(1)
        assert result is None


# ─── Tests: CountingLine ─────────────────────────────────────────────────────

class TestCountingLine:
    
    def test_count_down(self):
        """Xe đi từ trên xuống (y tăng)."""
        line = CountingLine(line_y=360, frame_width=1280, tolerance=5)
        
        # Xe đi từ y=100 → y=400 (qua vạch y=360)
        line.update(track_id=1, center_x=100, center_y=100, frame_idx=0)
        line.update(track_id=1, center_x=100, center_y=400, frame_idx=1)
        
        assert line.count_down == 1
        assert line.count_up == 0
        assert line.total_count == 1
    
    def test_count_up(self):
        """Xe đi từ dưới lên (y giảm)."""
        line = CountingLine(line_y=360, frame_width=1280, tolerance=5)
        
        # Xe đi từ y=500 → y=200 (qua vạch y=360)
        line.update(track_id=2, center_x=100, center_y=500, frame_idx=0)
        line.update(track_id=2, center_x=100, center_y=200, frame_idx=1)
        
        assert line.count_up == 1
        assert line.count_down == 0
    
    def test_no_double_count(self):
        """Mỗi xe chỉ được đếm 1 lần."""
        line = CountingLine(line_y=360, frame_width=1280)
        
        # Xe qua vạch nhiều lần
        positions = [100, 400, 300, 420]  # Lên xuống qua vạch
        for i, y in enumerate(positions):
            line.update(track_id=1, center_x=100, center_y=y, frame_idx=i)
        
        assert line.total_count == 1  # Chỉ đếm lần đầu
    
    def test_no_cross_if_same_side(self):
        """Xe không qua vạch thì không đếm."""
        line = CountingLine(line_y=360, frame_width=1280)
        
        # Xe chỉ ở trên vạch
        for i in range(5):
            line.update(track_id=1, center_x=100, center_y=float(100 + i*10))
        
        assert line.total_count == 0
    
    def test_multiple_vehicles(self):
        """Nhiều xe độc lập."""
        line = CountingLine(line_y=360, frame_width=1280)
        
        # Xe 1 đi xuống
        line.update(1, 100, 100, frame_idx=0)
        line.update(1, 100, 400, frame_idx=1)
        
        # Xe 2 đi lên
        line.update(2, 200, 500, frame_idx=0)
        line.update(2, 200, 200, frame_idx=1)
        
        assert line.total_count == 2
        assert line.count_down == 1
        assert line.count_up == 1
    
    def test_reset(self):
        """Test reset bộ đếm."""
        line = CountingLine(line_y=360, frame_width=1280)
        line.update(1, 100, 100, frame_idx=0)
        line.update(1, 100, 400, frame_idx=1)
        
        line.reset_counts()
        assert line.total_count == 0
        assert line.count_up == 0
        assert line.count_down == 0
    
    def test_is_near_line(self):
        """Test kiểm tra vùng gần vạch."""
        line = CountingLine(line_y=360, frame_width=1280, tolerance=5)
        
        assert line.is_near_line(358)   # Trong vùng ±15px (3*tolerance)
        assert line.is_near_line(375)   # Trong vùng
        assert not line.is_near_line(200)  # Ngoài vùng
    
    def test_crossing_event_recorded(self):
        """Test sự kiện crossing được ghi lại."""
        line = CountingLine(line_y=360, frame_width=1280)
        line.update(1, 100, 100, frame_idx=5, class_id=2, speed_kmh=60.0)
        line.update(1, 100, 400, frame_idx=6, class_id=2, speed_kmh=60.0)
        
        assert len(line.crossing_events) == 1
        event = line.crossing_events[0]
        assert event["track_id"] == 1
        assert event["direction"] == "down"
        assert event["class_id"] == 2


# ─── Run tests ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Chạy tests đơn giản không cần pytest
    import traceback
    
    test_classes = [
        TestKalmanBoxTracker,
        TestIoU,
        TestSORTTracker,
        TestCameraCalibrator,
        TestSpeedEstimator,
        TestCountingLine,
    ]
    
    total = 0
    passed = 0
    failed = 0
    
    print("\n" + "=" * 60)
    print("  CHẠY UNIT TESTS")
    print("=" * 60)
    
    for cls in test_classes:
        print(f"\n📦 {cls.__name__}")
        instance = cls()
        
        for method_name in dir(instance):
            if not method_name.startswith("test_"):
                continue
            
            total += 1
            
            # Setup
            if hasattr(instance, "setup_method"):
                instance.setup_method()
            
            try:
                getattr(instance, method_name)()
                print(f"  ✅ {method_name}")
                passed += 1
            except AssertionError as e:
                print(f"  ❌ {method_name}: {e}")
                failed += 1
            except Exception as e:
                print(f"  ❌ {method_name}: {type(e).__name__}: {e}")
                failed += 1
    
    print("\n" + "=" * 60)
    print(f"  KẾT QUẢ: {passed}/{total} tests PASSED")
    if failed > 0:
        print(f"  FAILED : {failed} tests")
    print("=" * 60)
    
    sys.exit(0 if failed == 0 else 1)
