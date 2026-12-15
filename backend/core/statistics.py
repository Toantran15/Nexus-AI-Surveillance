"""
Module: statistics.py
Nhiệm vụ: Theo dõi thống kê real-time (số người, anomaly ratio, FPS)
"""

import time
from collections import deque
from threading import Lock


class Statistics:
    """Lớp theo dõi thống kê hệ thống"""
    
    def __init__(self, window_size=30):
        self.lock = Lock()
        self.window_size = window_size
        
        # FPS tracking
        self.frame_times = deque(maxlen=window_size)
        self.last_frame_time = time.time()
        
        # Detection tracking
        self.person_counts = deque(maxlen=window_size)
        self.anomaly_flags = deque(maxlen=window_size)
        self.anomaly_scores = deque(maxlen=window_size)
        
        # Totals
        self.total_frames = 0
        self.total_anomalies = 0
        
        # Debounce database logging
        self.last_db_log_time = 0.0
    
    def update_frame(self, person_count: int, has_anomaly: bool, anomaly_score: float):
        """Cập nhật thống kê mỗi frame"""
        with self.lock:
            now = time.time()
            dt = now - self.last_frame_time
            self.last_frame_time = now
            
            self.frame_times.append(dt)
            self.person_counts.append(person_count)
            self.anomaly_flags.append(1 if has_anomaly else 0)
            self.anomaly_scores.append(anomaly_score)
            
            self.total_frames += 1
            if has_anomaly:
                self.total_anomalies += 1
    
    def get_stats(self) -> dict:
        """Lấy thống kê hiện tại"""
        with self.lock:
            if not self.frame_times:
                return {
                    "fps": 0,
                    "current_people": 0,
                    "avg_people": 0,
                    "anomaly_ratio": 0,
                    "anomaly_count": 0,
                    "total_frames": 0,
                    "total_anomalies": 0,
                    "people_history": [],
                    "anomaly_history": [],
                    "current_anomaly_score": 0.0,
                }
            
            # FPS
            avg_frame_time = sum(self.frame_times) / len(self.frame_times)
            fps = 1.0 / avg_frame_time if avg_frame_time > 0 else 0
            
            # Người
            current_people = self.person_counts[-1] if self.person_counts else 0
            avg_people = sum(self.person_counts) / len(self.person_counts) if self.person_counts else 0
            
            # Anomaly ratio
            anomaly_count = sum(self.anomaly_flags)
            total_frames_in_window = len(self.anomaly_flags)
            anomaly_ratio = (anomaly_count / total_frames_in_window * 100) if total_frames_in_window > 0 else 0
            
            current_anomaly_score = self.anomaly_scores[-1] if self.anomaly_scores else 0.0
            
            return {
                "fps": round(fps, 2),
                "current_people": current_people,
                "avg_people": round(avg_people, 1),
                "anomaly_ratio": round(anomaly_ratio, 1),
                "anomaly_count": anomaly_count,
                "total_frames": self.total_frames,
                "total_anomalies": self.total_anomalies,
                "people_history": list(self.person_counts),
                "anomaly_history": list(self.anomaly_scores),
                "current_anomaly_score": round(current_anomaly_score, 4),
            }
    
    def reset(self):
        """Reset toàn bộ thống kê"""
        with self.lock:
            self.frame_times.clear()
            self.person_counts.clear()
            self.anomaly_flags.clear()
            self.anomaly_scores.clear()
            self.total_frames = 0
            self.total_anomalies = 0
            self.last_frame_time = time.time()
            self.last_db_log_time = 0.0


# Global instance
global_stats = Statistics()
