# 🚗 Traffic Flow Counter & Speed Estimator

Desktop Application phân tích video camera giao thông, sử dụng **YOLO** để phát hiện xe, **SORT** (Kalman Filter + Hungarian Algorithm) để tracking, và **Camera Calibration** để ước tính tốc độ.

---

## 📐 Kiến trúc hệ thống

```
traffic_counter/
│
├── main.py                    # Entry point
├── demo_headless.py           # Demo không cần GUI
├── requirements.txt
│
├── config/
│   └── settings.py            # Tất cả cấu hình hệ thống (dataclasses)
│
├── core/                      # Business logic chính
│   ├── detector.py            # VehicleDetector (YOLO - Ultralytics / OpenCV DNN)
│   ├── sort_tracker.py        # SORT Tracker (Kalman Filter + Hungarian)
│   ├── calibration.py         # CameraCalibrator, SpeedEstimator, CountingLine
│   └── video_processor.py     # Pipeline điều phối chính
│
├── ui/
│   └── app.py                 # Giao diện Tkinter Desktop App
│
├── utils/
│   └── exporter.py            # Xuất CSV, JSON, báo cáo
│
└── tests/
    └── test_core.py           # Unit tests
```

---

## 🧠 Giải thích thuật toán

### 1. YOLO Detection

YOLO (You Only Look Once) phát hiện xe trong mỗi frame.  
Hỗ trợ 2 backend:
- **Ultralytics YOLOv8** (nếu cài `pip install ultralytics`)
- **OpenCV DNN + YOLOv3-tiny** (tự tải khi chạy lần đầu, không cần GPU)

Các lớp xe phát hiện (COCO dataset):
| ID | Tên | Màu |
|----|-----|-----|
| 2  | Car | Xanh lá |
| 3  | Motorcycle | Cam |
| 5  | Bus | Tím |
| 7  | Truck | Cam đậm |

### 2. SORT Tracking (Simple Online and Realtime Tracking)

Mỗi frame, SORT thực hiện 5 bước:

```
Frame(t)
  │
  ├─► [1. PREDICT] Mỗi KalmanBoxTracker dự đoán vị trí tiếp theo
  │       x̂(k|k-1) = F · x̂(k-1|k-1)
  │       P(k|k-1)  = F · P · Fᵀ + Q
  │
  ├─► [2. COMPUTE IoU] Tính ma trận IoU(detections × trackers)
  │
  ├─► [3. HUNGARIAN] Gán detection cho tracker tối ưu
  │       minimize cost = maximize IoU
  │
  ├─► [4. UPDATE] Cập nhật Kalman Filter cho matched trackers
  │       K = P · Hᵀ · (H·P·Hᵀ + R)⁻¹    (Kalman Gain)
  │       x = x + K · (z - H·x)             (State update)
  │       P = (I - K·H) · P                 (Covariance update)
  │
  └─► [5. MANAGE] Tạo tracker mới / xóa tracker cũ
```

**Kalman Filter State Vector** (8D):
```
x = [cx, cy, area, aspect_ratio, dcx, dcy, d_area, d_aspect]
        ↑ Vị trí              ↑ Vận tốc (dx/dt)
```

### 3. Camera Calibration & Speed Estimation

```
Người dùng chọn 2 điểm tham chiếu:
    P1 = (x1, y1) pixels
    P2 = (x2, y2) pixels
    D_real = khoảng cách thực tế (mét)

Tính:
    pixel_distance = √((x2-x1)² + (y2-y1)²)
    pixels_per_meter = pixel_distance / D_real

Ước tính tốc độ:
    displacement_px = |y(t) - y(t-1)|  (trung bình N frame)
    speed_m_per_frame = displacement_px / pixels_per_meter
    speed_m_per_s = speed_m_per_frame × FPS
    speed_km_per_h = speed_m_per_s × 3.6
```

### 4. Counting Line

Vạch ảo nằm ngang tại tọa độ y = `line_y`.  
Xe được đếm khi tâm bounding box đi qua vạch:

```
prev_y > line_y AND curr_y ≤ line_y  →  "Up"   ⬆
prev_y < line_y AND curr_y ≥ line_y  →  "Down" ⬇
```

Mỗi track_id chỉ được đếm **đúng 1 lần**.

---

## 🚀 Cài đặt & Chạy

### Yêu cầu hệ thống
- Python 3.9+
- Windows / Linux / macOS
- RAM: 4GB+ (8GB khuyến nghị)
- GPU: Không bắt buộc (CPU cũng chạy được)

### Cài đặt

```bash
# Clone hoặc giải nén project
cd traffic_counter

# Cài thư viện
pip install -r requirements.txt

# (Khuyến nghị) Cài YOLO
pip install ultralytics
```

### Chạy Desktop App (GUI)

```bash
python main.py
```

### Chạy Demo không cần GUI

```bash
# Tạo video test tự động và xử lý
python demo_headless.py

# Dùng video của bạn
python demo_headless.py --video my_video.mp4

# Tùy chỉnh thêm
python demo_headless.py --video video.mp4 --ppm 25.0 --max-frames 500
```

### Chạy Unit Tests

```bash
# Chạy tất cả tests
python tests/test_core.py

# Hoặc dùng pytest
pip install pytest
pytest tests/ -v
```

---

## 🖥️ Hướng dẫn sử dụng GUI

### Bước 1: Mở video
- Click **📂 Mở File Video** → chọn file MP4/AVI/...
- Hoặc **📷 Mở Webcam** để dùng camera trực tiếp

### Bước 2: Calibrate camera (tùy chọn)
- Click **🎯 Chọn 2 điểm tham chiếu**
- Click 2 điểm trên đường có khoảng cách đã biết
- Nhập khoảng cách thực tế (mét)
- Hoặc nhập trực tiếp giá trị **Pixels/Meter**

### Bước 3: Đặt vạch đếm
- Kéo **slider vị trí (%)** để di chuyển vạch đếm

### Bước 4: Bắt đầu
- Click **▶ Bắt đầu** để xử lý video
- Click **⏸ Dừng** để tạm dừng
- Click **⏹ Kết thúc** để dừng hoàn toàn

### Bước 5: Xuất dữ liệu
- **📊 Xuất CSV**: Danh sách từng xe với thời gian, tốc độ, loại
- **📄 Xuất Báo Cáo**: Tổng hợp dạng text

---

## 📊 Định dạng dữ liệu xuất

### CSV (traffic_log_YYYYMMDD_HHMMSS.csv)
```
frame,track_id,direction,class,speed_kmh,x,y
150,3,down,Car,52.3,640.5,361.2
183,7,up,Motorcycle,38.1,320.1,358.8
```

### Báo cáo Text
```
==================================================
    BÁO CÁO PHÂN TÍCH LƯU LƯỢNG GIAO THÔNG
==================================================
Tổng số xe đếm được    : 47
  Hướng lên (Up)       : 23
  Hướng xuống (Down)   : 24
...
```

---

## ⚙️ Cấu hình nâng cao

Chỉnh sửa `config/settings.py`:

```python
# Thay đổi model YOLO
yolo.model_path = "yolov8s.pt"   # Lớn hơn = chính xác hơn

# Thay đổi confidence threshold
yolo.confidence_threshold = 0.5   # Tăng = ít false positive hơn

# Thay đổi SORT parameters
sort.max_age = 30      # Giữ track lâu hơn khi mất detection
sort.min_hits = 3      # Cần detect nhiều lần hơn mới hiện track

# Camera calibration
calibration.pixels_per_meter = 25.0  # Giá trị mặc định
```

---

## 🔍 Xử lý lỗi thường gặp

| Lỗi | Nguyên nhân | Giải pháp |
|-----|-------------|-----------|
| `ModuleNotFoundError: tkinter` | Python thiếu tkinter | Linux: `sudo apt install python3-tk` |
| YOLO không tải được | Không có internet / thiếu ultralytics | `pip install ultralytics` |
| FPS quá thấp | CPU yếu | Giảm `input_size` xuống 320 |
| Tốc độ không chính xác | Calibration sai | Hiệu chuẩn lại với 2 điểm tham chiếu |

---

## 📚 Tài liệu tham khảo

- **SORT Algorithm**: Bewley et al. (2016) - [arxiv.org/abs/1602.00763](https://arxiv.org/abs/1602.00763)
- **YOLOv8**: Ultralytics - [docs.ultralytics.com](https://docs.ultralytics.com)
- **Kalman Filter**: Welch & Bishop (2006) - "An Introduction to the Kalman Filter"
- **Hungarian Algorithm**: Kuhn (1955) - "The Hungarian Method for the Assignment Problem"
- **OpenCV DNN**: [docs.opencv.org/4.x/d2/d58/tutorial_table_of_content_dnn.html](https://docs.opencv.org)
