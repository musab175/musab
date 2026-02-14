"""
Preview Display Module - CLEAN VERSION
Single-pass drawing, no overlapping, clear text
"""

import cv2
import numpy as np

class PreviewDisplay:
    def __init__(self, config, instructions):
        self.config = config
        self.instructions = instructions
        
        # ============= FONT SETTINGS =============
        self.font = cv2.FONT_HERSHEY_DUPLEX  # Cleaner font
        self.font_scale_large = 0.8
        self.font_scale_medium = 0.6
        self.font_scale_small = 0.5
        
        self.font_color_white = (255, 255, 255)
        self.font_color_yellow = (0, 255, 255)
        self.font_color_green = (0, 255, 0)
        self.font_color_red = (0, 0, 255)
        self.font_color_cyan = (255, 255, 0)
        
        # ============= LAYOUT POSITIONS =============
        # Top bar (0-60px)
        self.top_bar_height = 60
        self.top_bar_y1 = 25
        self.top_bar_y2 = 50
        
        # Bottom bar (height-60 to height)
        self.bottom_bar_height = 60
        
        # Class info (right side)
        self.class_info_x = None  # Set dynamically
        self.class_info_y = 35
        
        # ============= CLEAN BUFFER =============
        self.last_frame = None
        
    def clear_frame(self, frame):
        """Ensure frame is clean before drawing"""
        # Make a fresh copy
        clean_frame = frame.copy()
        return clean_frame
    
    def draw_top_bar(self, frame, is_recording, current_class):
        """Draw clean top status bar - SINGLE PASS"""
        h, w = frame.shape[:2]
        
        # Draw solid black background
        cv2.rectangle(frame, (0, 0), (w, self.top_bar_height), (0, 0, 0), -1)
        
        # ============= LEFT SIDE - STATUS =============
        status_text = "🔴 RECORDING" if is_recording else "🟢 READY"
        status_color = self.font_color_red if is_recording else self.font_color_green
        
        cv2.putText(frame, status_text, 
                   (20, self.top_bar_y1),
                   self.font, self.font_scale_large, 
                   status_color, 2)
        
        # ============= RIGHT SIDE - CLASS =============
        class_text = f"Class: {current_class}"
        text_size = cv2.getTextSize(class_text, self.font, self.font_scale_large, 2)[0]
        class_x = w - text_size[0] - 20
        
        cv2.putText(frame, class_text,
                   (class_x, self.top_bar_y1),
                   self.font, self.font_scale_large,
                   self.font_color_yellow, 2)
        
        return frame
    
    def draw_progress_bar(self, frame, current, total, sample_count, target_count):
        """Draw clean progress bar - BOTTOM"""
        h, w = frame.shape[:2]
        
        # Progress bar at bottom
        bar_y = h - 40
        bar_h = 15
        bar_w = w - 40
        
        # Background
        cv2.rectangle(frame, (20, bar_y), (20 + bar_w, bar_y + bar_h), 
                     (50, 50, 50), -1)
        
        # Progress
        if total > 0:
            progress = min(current / total, 1.0)
            progress_w = int(bar_w * progress)
            
            # Color based on progress
            if progress < 0.3:
                color = (0, 0, 255)  # Red
            elif progress < 0.7:
                color = (0, 165, 255)  # Orange
            else:
                color = (0, 255, 0)  # Green
            
            cv2.rectangle(frame, (20, bar_y), (20 + progress_w, bar_y + bar_h),
                         color, -1)
        
        # Text - SEPARATE LINE, NOT ON BAR
        progress_text = f"Sequence: {current}/{total}"
        cv2.putText(frame, progress_text,
                   (20, bar_y - 10),
                   self.font, self.font_scale_medium,
                   self.font_color_white, 1)
        
        # Sample count - RIGHT SIDE
        sample_text = f"Samples: {sample_count}/{target_count}"
        text_size = cv2.getTextSize(sample_text, self.font, self.font_scale_medium, 1)[0]
        sample_x = w - text_size[0] - 20
        
        cv2.putText(frame, sample_text,
                   (sample_x, bar_y - 10),
                   self.font, self.font_scale_medium,
                   self.font_color_cyan, 1)
        
        return frame
    
    def draw_recording_indicator(self, frame, is_recording, progress=None):
        """Draw clean recording indicator - TOP RIGHT CORNER"""
        if not is_recording:
            return frame
        
        h, w = frame.shape[:2]
        
        # Red dot
        cv2.circle(frame, (w - 40, 25), 8, (0, 0, 255), -1)
        cv2.circle(frame, (w - 40, 25), 10, (255, 255, 255), 1)
        
        # "REC" text
        cv2.putText(frame, "REC", 
                   (w - 70, 30),
                   self.font, self.font_scale_small,
                   self.font_color_red, 2)
        
        # Frame counter
        if progress is not None:
            cv2.putText(frame, f"{progress}/30", 
                       (w - 110, 55),
                       self.font, self.font_scale_small,
                       self.font_color_white, 1)
        
        return frame
    
    def draw_instructions(self, frame, show=True):
        """Draw instructions - BOTTOM LEFT CORNER"""
        if not show:
            return frame
        
        h, w = frame.shape[:2]
        
        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, h - 180), (300, h - 20), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Instructions
        y_offset = h - 160
        lines = [
            "CONTROLS:",
            "SPACE - Start/Stop",
            "N/P - Next/Prev Class",
            "Z - Zoom out/in",
            "G - Toggle Guide",
            "ESC - Exit"
        ]
        
        for line in lines:
            cv2.putText(frame, line,
                       (20, y_offset),
                       self.font, self.font_scale_small,
                       (200, 200, 200), 1)
            y_offset += 25
        
        return frame
    
    def draw_body_guide(self, frame, show=True):
        """Draw clean body positioning guide"""
        if not show:
            return frame
        
        h, w = frame.shape[:2]
        
        # Very light overlay
        overlay = frame.copy()
        
        # Head zone (top) - dotted line
        head_y1 = int(h * 0.05)
        head_y2 = int(h * 0.25)
        self._draw_dotted_rectangle(overlay, 
                                   (int(w*0.3), head_y1),
                                   (int(w*0.7), head_y2),
                                   (255, 200, 100), 1)
        
        # Torso zone (middle) - dotted line
        torso_y1 = int(h * 0.3)
        torso_y2 = int(h * 0.7)
        self._draw_dotted_rectangle(overlay,
                                   (int(w*0.2), torso_y1),
                                   (int(w*0.8), torso_y2),
                                   (100, 255, 100), 1)
        
        # Hand zones - dotted circles
        self._draw_dotted_circle(overlay,
                                (int(w*0.1), int(h*0.5)),
                                int(h*0.1),
                                (100, 100, 255), 1)
        self._draw_dotted_circle(overlay,
                                (int(w*0.9), int(h*0.5)),
                                int(h*0.1),
                                (100, 100, 255), 1)
        
        # Blend - VERY transparent
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        
        # Only show warning if really needed
        if h < 400:
            cv2.putText(frame, "MOVE BACK FOR FULL BODY", 
                       (int(w*0.3), int(h*0.5)),
                       self.font, self.font_scale_small,
                       (0, 0, 255), 1)
        
        return frame
    
    def _draw_dotted_rectangle(self, img, pt1, pt2, color, thickness=1):
        """Draw dotted rectangle"""
        x1, y1 = pt1
        x2, y2 = pt2
        
        # Top edge
        for x in range(x1, x2, 10):
            cv2.line(img, (x, y1), (min(x+5, x2), y1), color, thickness)
        # Bottom edge
        for x in range(x1, x2, 10):
            cv2.line(img, (x, y2), (min(x+5, x2), y2), color, thickness)
        # Left edge
        for y in range(y1, y2, 10):
            cv2.line(img, (x1, y), (x1, min(y+5, y2)), color, thickness)
        # Right edge
        for y in range(y1, y2, 10):
            cv2.line(img, (x2, y), (x2, min(y+5, y2)), color, thickness)
    
    def _draw_dotted_circle(self, img, center, radius, color, thickness=1):
        """Draw dotted circle"""
        for angle in range(0, 360, 15):
            x = int(center[0] + radius * np.cos(np.radians(angle)))
            y = int(center[1] + radius * np.sin(np.radians(angle)))
            cv2.circle(img, (x, y), 1, color, thickness)
    
    def draw_fps(self, frame, fps):
        """Draw FPS - BOTTOM RIGHT CORNER"""
        h, w = frame.shape[:2]
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(frame, fps_text,
                   (w - 100, h - 60),
                   self.font, self.font_scale_small,
                   (200, 200, 200), 1)
        return frame
    
    def draw_all(self, frame, state):
        """
        SINGLE PASS DRAWING - NO OVERLAP
        Draw everything in ONE clean pass
        """
        # Start with clean frame
        frame = self.clear_frame(frame)
        
        # ============= DRAW IN ORDER (TOP TO BOTTOM) =============
        
        # 1. TOP BAR (ALWAYS)
        frame = self.draw_top_bar(frame, state['is_recording'], state['class'])
        
        # 2. RECORDING INDICATOR (TOP RIGHT)
        frame = self.draw_recording_indicator(frame, state['is_recording'], 
                                            state.get('sequence_progress'))
        
        # 3. BODY GUIDE (if enabled)
        if state.get('show_body_guide', False):
            frame = self.draw_body_guide(frame, True)
        
        # 4. PROGRESS BAR (BOTTOM)
        frame = self.draw_progress_bar(frame,
                                      state['sequence_progress'],
                                      state['sequence_length'],
                                      state['sample_count'],
                                      state['target_count'])
        
        # 5. INSTRUCTIONS (if enabled)
        if state.get('show_instructions', False):
            frame = self.draw_instructions(frame, True)
        
        # 6. FPS (BOTTOM RIGHT)
        frame = self.draw_fps(frame, state['fps'])
        
        return frame