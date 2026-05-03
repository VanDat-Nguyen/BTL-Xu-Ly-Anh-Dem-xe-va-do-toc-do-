"""
demo_headless.py
================
Demo chạy không cần GUI (headless mode).
Xử lý video và xuất ra video đã annotate + báo cáo CSV.

Dùng để:
- Test pipeline hoạt động đúng
- Chạy trên server không có màn hình
- Demo nhanh kết quả

Cách dùng:
    python demo_headless.py --video path/to/video.mp4
    python demo_headless.py --video path/to/video.mp4 --ppm 25.0 --output result.mp4
"""

import sys
import os
import argparse
import time
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("demo")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

from config.settings import DEFAULT_CONFIG, AppConfig, YOLOConfig, CalibrationConfig
from core.video_processor import VideoProcessor
from utils.exporter import DataExporter


def parse_args():
    parser = argparse.ArgumentParser(
        description="Traffic Flow Counter - Headless Demo"
    )
    parser.add_argument(
        "--video", type=str, default=None,
        help="Đường dẫn file video (để trống sẽ tạo video test)"
    )
    parser.add_argument(
        "--output", type=str, default="output_annotated.mp4",
        help="File video output (mặc định: output_annotated.mp4)"
    )
    parser.add_argument(
        "--ppm", type=float, default=20.0,
        help="Pixels per meter cho calibration (mặc định: 20.0)"
    )
    parser.add_argument(
        "--max-frames", type=int, default=300,
        help="Số frame tối đa xử lý (mặc định: 300)"
    )
    parser.add_argument(
        "--conf", type=float, default=0.4,
        help="YOLO confidence threshold (mặc định: 0.4)"
    )
    return parser.parse_args()


def create_test_video(output_path: str, n_frames: int = 200) -> str:
    """
    Tạo video test giả lập xe di chuyển (khi không có video thực).
    Dùng OpenCV để vẽ các hình chữ nhật di chuyển mô phỏng xe.
    """
    logger.info(f"Tạo video test: {output_path}")
    
    width, height = 1280, 720
    fps = 25.0
    
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not writer.isOpened():
        raise IOError(f"Không thể tạo video writer: {output_path}")
    
    # Các "xe" giả lập: (x, y, w, h, speed_px, color, class_name)
    vehicles = [
        {"x": -100, "y": 200, "w": 80, "h": 45, "speed": 8,
         "color": (0, 200, 50),  "label": "Car", "lane": 0},
        {"x": -200, "y": 280, "w": 120, "h": 60, "speed": 5,
         "color": (0, 100, 255), "label": "Bus", "lane": 1},
        {"x": -50,  "y": 360, "w": 60,  "h": 35, "speed": 12,
         "color": (0, 165, 255), "label": "Motorcycle", "lane": 2},
        {"x": -300, "y": 440, "w": 140, "h": 65, "speed": 6,
         "color": (255, 0, 200), "label": "Truck", "lane": 3},
        {"x": -150, "y": 160, "w": 75,  "h": 42, "speed": 10,
         "color": (0, 200, 50),  "label": "Car", "lane": 4},
    ]
    
    # Thêm xe đi ngược chiều (từ phải sang trái)
    oncoming = [
        {"x": width+50, "y": 500, "w": 80, "h": 45, "speed": -7,
         "color": (50, 200, 255), "label": "Car", "lane": 5},
        {"x": width+100,"y": 580, "w": 70, "h": 40, "speed": -9,
         "color": (50, 200, 255), "label": "Car", "lane": 6},
    ]
    vehicles.extend(oncoming)
    
    counting_line_y = height // 2
    
    for frame_idx in range(n_frames):
        # Nền đường
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Vẽ nền đường (màu xám nhạt)
        frame[:] = (50, 50, 50)
        
        # Vẽ làn đường
        road_y1, road_y2 = 140, height - 80
        cv2.rectangle(frame, (0, road_y1), (width, road_y2), (80, 80, 80), -1)
        
        # Vẽ vạch làn đường (đứt quãng)
        for lane_y in range(road_y1 + 80, road_y2, 80):
            for dash_x in range(0, width, 60):
                cv2.line(frame, (dash_x, lane_y), (dash_x + 35, lane_y),
                         (200, 200, 100), 2)
        
        # Viền đường
        cv2.line(frame, (0, road_y1), (width, road_y1), (255, 255, 255), 3)
        cv2.line(frame, (0, road_y2), (width, road_y2), (255, 255, 255), 3)
        
        # Vẽ counting line
        cv2.line(frame, (0, counting_line_y),
                 (width, counting_line_y), (0, 255, 255), 3)
        cv2.putText(frame, "COUNTING LINE",
                    (10, counting_line_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Di chuyển và vẽ xe
        for v in vehicles:
            v["x"] += v["speed"]
            
            # Wrap around
            if v["speed"] > 0 and v["x"] > width + 200:
                v["x"] = -v["w"] - 50
            elif v["speed"] < 0 and v["x"] < -v["w"] - 200:
                v["x"] = width + 50
            
            x, y, w, h = int(v["x"]), v["y"], v["w"], v["h"]
            
            if -w <= x <= width:
                # Body xe
                cv2.rectangle(frame, (x, y), (x+w, y+h), v["color"], -1)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255,255,255), 1)
                
                # Kính xe
                kx = x + int(w * 0.15)
                kw = int(w * 0.7)
                kh = int(h * 0.4)
                cv2.rectangle(frame, (kx, y+3), (kx+kw, y+3+kh),
                              (150, 200, 255), -1)
                
                # Bánh xe
                wy = y + h - 5
                cv2.circle(frame, (x + int(w*0.2), wy), 8, (30,30,30), -1)
                cv2.circle(frame, (x + int(w*0.8), wy), 8, (30,30,30), -1)
                
                # Label
                cv2.putText(frame, v["label"],
                            (x, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            v["color"], 1, cv2.LINE_AA)
        
        # Thông tin frame
        info_text = [
            f"Frame: {frame_idx+1}/{n_frames}",
            f"Simulated Traffic Video",
            f"Counting Line @ y={counting_line_y}",
        ]
        for i, t in enumerate(info_text):
            cv2.putText(frame, t, (10, 30 + i*22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (200, 200, 200), 1, cv2.LINE_AA)
        
        writer.write(frame)
    
    writer.release()
    logger.info(f"Video test đã tạo: {output_path} ({n_frames} frames)")
    return output_path


def run_demo(args):
    """Chạy pipeline xử lý video headless."""
    
    # ── Chuẩn bị video ────────────────────────────────────────────────────────
    video_path = args.video
    if video_path is None or not os.path.exists(video_path):
        logger.info("Không có video thực → Tạo video test mô phỏng...")
        test_video_path = "test_traffic.mp4"
        video_path = create_test_video(test_video_path, n_frames=args.max_frames)
    
    # ── Cấu hình ─────────────────────────────────────────────────────────────
    config = DEFAULT_CONFIG
    config.calibration.pixels_per_meter = args.ppm
    config.yolo.confidence_threshold = args.conf
    
    # ── Khởi tạo processor ───────────────────────────────────────────────────
    logger.info("Khởi tạo VideoProcessor...")
    processor = VideoProcessor(config)
    
    if not processor.open_video(video_path):
        logger.error(f"Không thể mở video: {video_path}")
        sys.exit(1)
    
    # ── Setup output video writer ─────────────────────────────────────────────
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = cv2.VideoWriter(
        args.output, fourcc,
        processor.video_fps,
        (processor.frame_width, processor.frame_height)
    )
    
    if not out_writer.isOpened():
        logger.error(f"Không thể tạo output video: {args.output}")
    
    # ── Vòng lặp xử lý ───────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("  BẮT ĐẦU XỬ LÝ VIDEO")
    logger.info("=" * 60)
    
    frame_count = 0
    start_time = time.time()
    prev_time = start_time
    
    try:
        while True:
            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
            
            ret, frame = processor.cap.read()
            if not ret:
                break
            
            # Xử lý frame
            result = processor.process_frame(frame)
            frame_count += 1
            
            # Ghi frame đã annotate
            if out_writer.isOpened():
                out_writer.write(result.annotated_frame)
            
            # Log tiến độ mỗi 30 frames
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                fps = frame_count / elapsed
                total = processor.total_frames or args.max_frames
                progress = frame_count / total * 100 if total > 0 else 0
                
                cl = processor.counting_line
                total_count = cl.total_count if cl else 0
                up = cl.count_up if cl else 0
                down = cl.count_down if cl else 0
                
                active_speeds = [t.speed_kmh for t in result.tracks 
                                 if t.speed_kmh > 1]
                avg_spd = sum(active_speeds)/len(active_speeds) if active_speeds else 0
                
                logger.info(
                    f"Frame {frame_count:4d} | "
                    f"Progress: {progress:5.1f}% | "
                    f"FPS: {fps:5.1f} | "
                    f"Tracks: {len(result.tracks):2d} | "
                    f"Count: {total_count} (↑{up}/↓{down}) | "
                    f"AvgSpd: {avg_spd:.1f}km/h"
                )
    
    except KeyboardInterrupt:
        logger.info("Đã dừng bởi người dùng.")
    
    finally:
        if out_writer.isOpened():
            out_writer.release()
        processor.release()
    
    # ── Kết quả cuối ─────────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    cl = processor.counting_line
    
    logger.info("\n" + "=" * 60)
    logger.info("  KẾT QUẢ XỬ LÝ")
    logger.info("=" * 60)
    logger.info(f"  Frames xử lý     : {frame_count}")
    logger.info(f"  Thời gian         : {elapsed:.2f}s")
    logger.info(f"  FPS trung bình    : {frame_count/elapsed:.1f}")
    logger.info(f"  Tổng xe đếm được  : {cl.total_count if cl else 0}")
    logger.info(f"  Xe đi lên         : {cl.count_up if cl else 0}")
    logger.info(f"  Xe đi xuống       : {cl.count_down if cl else 0}")
    
    if processor.vehicle_type_counts:
        logger.info("  Phân loại xe:")
        for vtype, cnt in processor.vehicle_type_counts.items():
            logger.info(f"    {vtype:<15}: {cnt}")
    
    logger.info(f"\n  Output video: {args.output}")
    logger.info("=" * 60)
    
    # ── Xuất CSV ─────────────────────────────────────────────────────────────
    if cl and cl.crossing_events:
        exporter = DataExporter()
        csv_path = exporter.export_csv(cl.crossing_events)
        logger.info(f"  CSV đã xuất: {csv_path}")
        
        # In thống kê tốc độ
        speeds = [e["speed_kmh"] for e in cl.crossing_events 
                  if e.get("speed_kmh", 0) > 0]
        if speeds:
            logger.info(f"\n  Thống kê tốc độ:")
            logger.info(f"    Trung bình : {sum(speeds)/len(speeds):.1f} km/h")
            logger.info(f"    Cao nhất   : {max(speeds):.1f} km/h")
            logger.info(f"    Thấp nhất  : {min(speeds):.1f} km/h")
    
    logger.info("\n✅ Demo hoàn tất!")


if __name__ == "__main__":
    args = parse_args()
    run_demo(args)
