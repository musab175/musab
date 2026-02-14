"""
Feature Extractor Module - TASK API VERSION
Must match EXACTLY what was used in training!
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time

class FeatureExtractor:
    """TASK API implementation - EXACT MATCH with training"""
    
    def __init__(self, models_dir="models"):
        print("⚡ Initializing Task API Feature Extractor...")
        
        self.models_dir = models_dir
        self.timestamp = 0
        
        # Face indices (MUST match training EXACTLY!)
        self.FACE_IDX = [
            61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
            78, 95, 88, 178, 87, 14, 317, 402, 318, 324
        ]
        self.feature_dim = 318
        
        # Initialize detectors (SAME AS TRAINING)
        self._init_detectors()
    
    def _init_detectors(self):
        """Initialize separate detectors - EXACTLY like training"""
        
        # ============= HAND LANDMARKER =============
        hand_model_path = f"{self.models_dir}/hand_landmarker.task"
        hand_options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=hand_model_path),
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            running_mode=vision.RunningMode.VIDEO
        )
        self.hand_detector = vision.HandLandmarker.create_from_options(hand_options)
        
        # ============= POSE LANDMARKER =============
        pose_model_path = f"{self.models_dir}/pose_landmarker_full.task"
        pose_options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=pose_model_path),
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            running_mode=vision.RunningMode.VIDEO
        )
        self.pose_detector = vision.PoseLandmarker.create_from_options(pose_options)
        
        # ============= FACE LANDMARKER =============
        face_model_path = f"{self.models_dir}/face_landmarker.task"
        face_options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=face_model_path),
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            running_mode=vision.RunningMode.VIDEO
        )
        self.face_detector = vision.FaceLandmarker.create_from_options(face_options)
        
        print("✅ Task API detectors initialized")
    
    def extract(self, frame):
        """Extract features using Task API - EXACT match with training"""
        self.timestamp += 33
        
        # Convert to MediaPipe Image
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        
        # Detect with ALL THREE detectors (SAME AS TRAINING)
        hand_result = self.hand_detector.detect_for_video(mp_image, self.timestamp)
        pose_result = self.pose_detector.detect_for_video(mp_image, self.timestamp)
        face_result = self.face_detector.detect_for_video(mp_image, self.timestamp)
        
        # Initialize arrays
        features = np.zeros(self.feature_dim, dtype=np.float32)
        idx = 0
        
        # ============= LEFT HAND (21 * 3 = 63) =============
        if hand_result and hand_result.hand_landmarks:
            # Find left hand (handedness)
            for i, handedness in enumerate(hand_result.handedness):
                if handedness[0].category_name == 'Left':
                    for lm in hand_result.hand_landmarks[i]:
                        features[idx:idx+3] = [lm.x, lm.y, lm.z]
                        idx += 3
                    break
            else:
                idx += 63  # No left hand found
        else:
            idx += 63
        
        # ============= RIGHT HAND (63) =============
        if hand_result and hand_result.hand_landmarks:
            # Find right hand
            for i, handedness in enumerate(hand_result.handedness):
                if handedness[0].category_name == 'Right':
                    for lm in hand_result.hand_landmarks[i]:
                        features[idx:idx+3] = [lm.x, lm.y, lm.z]
                        idx += 3
                    break
            else:
                idx += 63
        else:
            idx += 63
        
        # ============= POSE (33 * 4 = 132) =============
        if pose_result and pose_result.pose_landmarks:
            for lm in pose_result.pose_landmarks[0]:
                features[idx:idx+4] = [lm.x, lm.y, lm.z, lm.visibility]
                idx += 4
        else:
            idx += 132
        
        # ============= FACE (20 * 3 = 60) =============
        if face_result and face_result.face_landmarks:
            for i in self.FACE_IDX:
                lm = face_result.face_landmarks[0][i]
                features[idx:idx+3] = [lm.x, lm.y, lm.z]
                idx += 3
        else:
            idx += 60
        
        return features, (hand_result, pose_result, face_result)
    
    def close(self):
        """Close all detectors"""
        self.hand_detector.close()
        self.pose_detector.close()
        self.face_detector.close()