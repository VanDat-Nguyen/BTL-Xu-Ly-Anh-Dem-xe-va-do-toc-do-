"""
Traffic Flow Counter & Speed Estimator
======================================
Desktop Application sử dụng YOLO + SORT Tracking + OpenCV
Môn: Xử lý ảnh

Author  : Traffic Analysis System
Version : 1.0.0
"""

import sys
import os

# Đảm bảo có thể import các module trong project
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ui.app import TrafficApp


def main():
    """Entry point chính của ứng dụng."""
    try:
        app = TrafficApp()
        app.run()
    except KeyboardInterrupt:
        print("\n[INFO] Ứng dụng đã được đóng bởi người dùng.")
    except Exception as e:
        print(f"[CRITICAL] Lỗi nghiêm trọng: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
