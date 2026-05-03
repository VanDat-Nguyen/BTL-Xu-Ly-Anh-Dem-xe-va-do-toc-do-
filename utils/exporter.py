"""
utils/exporter.py
=================
Xuất dữ liệu thống kê ra CSV, JSON, và video.
"""

import csv
import json
import os
import datetime
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class DataExporter:
    """Xuất dữ liệu traffic ra các định dạng khác nhau."""
    
    def __init__(self, export_dir: str = "exports"):
        self.export_dir = export_dir
        os.makedirs(export_dir, exist_ok=True)
    
    def _timestamp(self) -> str:
        return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def export_csv(
        self,
        crossing_events: List[Dict],
        filename: Optional[str] = None
    ) -> str:
        """Xuất danh sách xe đã đếm ra CSV."""
        if filename is None:
            filename = f"traffic_log_{self._timestamp()}.csv"
        
        filepath = os.path.join(self.export_dir, filename)
        
        fieldnames = ["frame", "track_id", "direction", "class", "speed_kmh", "x", "y"]
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for event in crossing_events:
                row = {k: event.get(k, "") for k in fieldnames}
                writer.writerow(row)
        
        logger.info(f"Đã xuất CSV: {filepath} ({len(crossing_events)} sự kiện)")
        return filepath
    
    def export_summary_json(
        self,
        stats: Dict,
        filename: Optional[str] = None
    ) -> str:
        """Xuất thống kê tổng hợp ra JSON."""
        if filename is None:
            filename = f"traffic_summary_{self._timestamp()}.json"
        
        filepath = os.path.join(self.export_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Đã xuất JSON summary: {filepath}")
        return filepath
    
    def export_report_txt(
        self,
        stats: Dict,
        filename: Optional[str] = None
    ) -> str:
        """Xuất báo cáo dạng text đọc được."""
        if filename is None:
            filename = f"traffic_report_{self._timestamp()}.txt"
        
        filepath = os.path.join(self.export_dir, filename)
        
        lines = [
            "=" * 60,
            "    BÁO CÁO PHÂN TÍCH LƯU LƯỢNG GIAO THÔNG",
            "=" * 60,
            f"Thời gian xuất báo cáo : {datetime.datetime.now().strftime('%d/%m/%Y %H:%M:%S')}",
            f"File video             : {stats.get('video_path', 'N/A')}",
            "",
            "─── KẾT QUẢ ĐẾM XE ────────────────────────────────────────",
            f"Tổng số xe đếm được    : {stats.get('total_count', 0)}",
            f"  Hướng lên (Up)       : {stats.get('count_up', 0)}",
            f"  Hướng xuống (Down)   : {stats.get('count_down', 0)}",
            "",
            "─── PHÂN LOẠI XE ───────────────────────────────────────────",
        ]
        
        for vtype, count in stats.get('vehicle_types', {}).items():
            lines.append(f"  {vtype:<20}: {count}")
        
        lines += [
            "",
            "─── TỐC ĐỘ ─────────────────────────────────────────────────",
            f"Tốc độ trung bình      : {stats.get('avg_speed', 0):.1f} km/h",
            f"Tốc độ cao nhất        : {stats.get('max_speed', 0):.1f} km/h",
            f"Tốc độ thấp nhất       : {stats.get('min_speed', 0):.1f} km/h",
            "",
            "─── HIỆU SUẤT XỬ LÝ ────────────────────────────────────────",
            f"Tổng frames xử lý      : {stats.get('processed_frames', 0)}",
            f"FPS trung bình         : {stats.get('avg_fps', 0):.1f}",
            f"Thời gian xử lý        : {stats.get('processing_time', 0):.1f}s",
            "=" * 60,
        ]
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        
        logger.info(f"Đã xuất báo cáo: {filepath}")
        return filepath
