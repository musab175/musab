"""
Webcam capture module - Handles camera initialization and frame capture
"""

import cv2
import time

class WebcamCapture:
    def __init__(self, config):
        self.config = config
        self.cap = None
        self.is_initialized = False
        self.fps = 0
        self.frame_count = 0
        self.fps_time = time.time()
        
    def initialize(self):
        """Initialize webcam with configured settings"""
        self.cap = cv2.VideoCapture(self.config['camera_id'])
        
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open webcam")
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config['frame_width'])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config['frame_height'])
        self.cap.set(cv2.CAP_PROP_FPS, self.config['fps'])
        
        self.is_initialized = True
        print(f"✅ Webcam initialized: {self.config['frame_width']}x{self.config['frame_height']}")
        
    def read(self):
        """Read a single frame"""
        if not self.is_initialized:
            self.initialize()
            
        ret, frame = self.cap.read()
        
        if ret:
            self.frame_count += 1
            if self.frame_count % 30 == 0:
                now = time.time()
                self.fps = 30 / (now - self.fps_time)
                self.fps_time = now
        
        return ret, frame
    
    def release(self):
        """Release webcam"""
        if self.cap:
            self.cap.release()
        print("📹 Webcam released")
    
    def get_fps(self):
        return self.fps