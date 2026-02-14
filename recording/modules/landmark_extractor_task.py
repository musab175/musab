"""
MediaPipe Task API Implementation
FIXED for MediaPipe 0.10.14 - Removes incompatible parameters
Uses pre-downloaded model files
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.framework.formats import landmark_pb2
import time
import os
from pathlib import Path

class LandmarkExtractorTask:
    """
    Uses MediaPipe Task API with pre-downloaded models
    - Removed incompatible parameters
    - Uses correct options for MediaPipe 0.10.14
    """
    
    def __init__(self, models_dir="models"):
        print("🚀 Initializing MediaPipe Task API...")
        
        # Use provided models directory
        self.models_dir = models_dir
        if not os.path.exists(self.models_dir):
            raise FileNotFoundError(f"Models directory not found: {self.models_dir}")
        
        print(f"📁 Using models from: {os.path.abspath(self.models_dir)}")
        
        # Initialize components
        self.hand_detector = None
        self.pose_detector = None
        self.face_detector = None
        
        self._init_detectors()
        
        # Face indices (subset for performance)
        self.FACE_IDX = [
            61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
            78, 95, 88, 178, 87, 14, 317, 402, 318, 324
        ]
        
        self.feature_dim = 318
        print("✅ MediaPipe Task API ready")
    
    def _init_detectors(self):
        """Initialize all task detectors - FIXED options"""
        try:
            # ============= HAND LANDMARKER =============
            hand_model_path = os.path.join(self.models_dir, 'hand_landmarker.task')
            if not os.path.exists(hand_model_path):
                raise FileNotFoundError(f"Hand model not found: {hand_model_path}")
            
            hand_options = vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(
                    model_asset_path=hand_model_path
                ),
                num_hands=2,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                running_mode=vision.RunningMode.VIDEO
            )
            self.hand_detector = vision.HandLandmarker.create_from_options(hand_options)
            print("✅ Hand detector initialized")
            
            # ============= POSE LANDMARKER =============
            pose_model_path = os.path.join(self.models_dir, 'pose_landmarker_full.task')
            if not os.path.exists(pose_model_path):
                raise FileNotFoundError(f"Pose model not found: {pose_model_path}")
            
            # FIXED: Removed 'output_segmentations' parameter - not supported in 0.10.14
            pose_options = vision.PoseLandmarkerOptions(
                base_options=python.BaseOptions(
                    model_asset_path=pose_model_path
                ),
                min_pose_detection_confidence=0.5,
                min_pose_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                running_mode=vision.RunningMode.VIDEO
                # output_segmentations removed - incompatible parameter
            )
            self.pose_detector = vision.PoseLandmarker.create_from_options(pose_options)
            print("✅ Pose detector initialized")
            
            # ============= FACE LANDMARKER =============
            face_model_path = os.path.join(self.models_dir, 'face_landmarker.task')
            if not os.path.exists(face_model_path):
                raise FileNotFoundError(f"Face model not found: {face_model_path}")
            
            # FIXED: Removed incompatible parameters
            face_options = vision.FaceLandmarkerOptions(
                base_options=python.BaseOptions(
                    model_asset_path=face_model_path
                ),
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                running_mode=vision.RunningMode.VIDEO
                # output_face_blendshapes and output_facial_transformation_matrixes removed
            )
            self.face_detector = vision.FaceLandmarker.create_from_options(face_options)
            print("✅ Face detector initialized")
            
        except Exception as e:
            print(f"❌ Failed to initialize detectors: {e}")
            raise
    
    def extract(self, frame, timestamp_ms=None):
        """
        Extract landmarks using Task API
        Returns: (feature_vector, visualization_data)
        """
        if timestamp_ms is None:
            timestamp_ms = int(time.time() * 1000)
        
        # Convert to MediaPipe Image
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        
        try:
            # Detect landmarks
            hand_result = self.hand_detector.detect_for_video(mp_image, timestamp_ms)
            pose_result = self.pose_detector.detect_for_video(mp_image, timestamp_ms)
            face_result = self.face_detector.detect_for_video(mp_image, timestamp_ms)
        except Exception as e:
            print(f"⚠️ Detection error: {e}")
            # Return zeros on error
            return np.zeros(self.feature_dim), (None, None, None)
        
        # Initialize arrays
        left_hand = np.zeros(21 * 3)
        right_hand = np.zeros(21 * 3)
        pose = np.zeros(33 * 4)
        face = np.zeros(len(self.FACE_IDX) * 3)
        
        # Extract hand landmarks
        if hand_result and hand_result.hand_landmarks:
            for idx, hand_landmarks in enumerate(hand_result.hand_landmarks[:2]):
                kp = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks]).flatten()
                if idx == 0:
                    left_hand = kp
                else:
                    right_hand = kp
        
        # Extract pose landmarks
        if pose_result and pose_result.pose_landmarks:
            pose = np.array([
                [lm.x, lm.y, lm.z, lm.visibility] 
                for lm in pose_result.pose_landmarks[0]
            ]).flatten()
        
        # Extract face landmarks
        if face_result and face_result.face_landmarks:
            face = np.array([
                [face_result.face_landmarks[0][i].x,
                 face_result.face_landmarks[0][i].y,
                 face_result.face_landmarks[0][i].z]
                for i in self.FACE_IDX
            ]).flatten()
        
        # Concatenate features
        keypoints = np.concatenate([left_hand, right_hand, pose, face])
        
        # Ensure correct dimension
        if keypoints.shape[0] != self.feature_dim:
            print(f"⚠️ Warning: Expected {self.feature_dim}, got {keypoints.shape[0]}")
            keypoints = np.zeros(self.feature_dim)
        
        # Return both features and results for visualization
        return keypoints, (hand_result, pose_result, face_result)
    
    def draw_landmarks(self, frame, results):
        """
        Draw landmarks using simple OpenCV drawing
        More reliable than MediaPipe's built-in drawer
        """
        hand_result, pose_result, face_result = results
        
        if hand_result is None and pose_result is None and face_result is None:
            return frame
        
        # Create copy for drawing
        annotated = frame.copy()
        h, w, _ = annotated.shape
        
        # Draw hand landmarks
        if hand_result and hand_result.hand_landmarks:
            for hand_landmarks in hand_result.hand_landmarks:
                # Draw connections
                connections = mp.solutions.hands.HAND_CONNECTIONS
                for connection in connections:
                    start_idx = connection[0]
                    end_idx = connection[1]
                    
                    start_lm = hand_landmarks[start_idx]
                    end_lm = hand_landmarks[end_idx]
                    
                    start_point = (int(start_lm.x * w), int(start_lm.y * h))
                    end_point = (int(end_lm.x * w), int(end_lm.y * h))
                    
                    cv2.line(annotated, start_point, end_point, (0, 255, 0), 2)
                
                # Draw landmarks
                for lm in hand_landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(annotated, (cx, cy), 4, (0, 0, 255), -1)
        
        # Draw pose landmarks
        if pose_result and pose_result.pose_landmarks:
            for pose_landmarks in pose_result.pose_landmarks:
                # Draw connections
                connections = mp.solutions.pose.POSE_CONNECTIONS
                for connection in connections:
                    start_idx = connection[0]
                    end_idx = connection[1]
                    
                    start_lm = pose_landmarks[start_idx]
                    end_lm = pose_landmarks[end_idx]
                    
                    start_point = (int(start_lm.x * w), int(start_lm.y * h))
                    end_point = (int(end_lm.x * w), int(end_lm.y * h))
                    
                    cv2.line(annotated, start_point, end_point, (255, 255, 0), 2)
                
                # Draw landmarks
                for lm in pose_landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(annotated, (cx, cy), 3, (255, 0, 255), -1)
        
        # Draw face landmarks (subset for performance)
        if face_result and face_result.face_landmarks:
            for face_landmarks in face_result.face_landmarks:
                for i in self.FACE_IDX[:10]:  # Draw fewer for performance
                    lm = face_landmarks[i]
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(annotated, (cx, cy), 1, (255, 255, 255), -1)
        
        return annotated
    
    def close(self):
        """Close all detectors"""
        if self.hand_detector:
            self.hand_detector.close()
        if self.pose_detector:
            self.pose_detector.close()
        if self.face_detector:
            self.face_detector.close()


# ============= BACKWARD COMPATIBILITY =============
class LandmarkExtractor:
    """Wrapper class for backward compatibility"""
    
    def __init__(self, models_dir="models"):
        self.task_extractor = LandmarkExtractorTask(models_dir)
        
    def extract(self, frame, timestamp_ms=None):
        return self.task_extractor.extract(frame, timestamp_ms)
    
    def draw_landmarks(self, frame, results):
        return self.task_extractor.draw_landmarks(frame, results)
    
    def close(self):
        self.task_extractor.close()