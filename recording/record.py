#!/usr/bin/env python
"""
Recording Script - Saves directly to training/data/raw/
No intermediate recording/output folder
"""

import os
import sys
import cv2
import numpy as np
import time
from pathlib import Path

# Add project to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import RECORDING_CONFIG, CLASSES, INSTRUCTIONS
from modules.webcam_capture import WebcamCapture
from modules.landmark_extractor_task import LandmarkExtractorTask
from modules.sequence_recorder import SequenceRecorder
from modules.preview_display import PreviewDisplay

class DataRecorder:
    def __init__(self):
        print("="*60)
        print("📹 SIGN LANGUAGE DATA COLLECTION - DIRECT SAVE MODE")
        print("="*60)
        
        # ============= TRAINING DATA DIRECTORY (ONLY LOCATION) =============
        self.training_dir = Path("../training/data/raw").absolute()
        os.makedirs(self.training_dir, exist_ok=True)
        print(f"📁 Saving directly to: {self.training_dir}")
        
        # Initialize components
        print("\n🔧 Initializing components...")
        
        try:
            self.camera = WebcamCapture(RECORDING_CONFIG)
            print("✅ WebcamCapture initialized")
        except Exception as e:
            print(f"❌ WebcamCapture failed: {e}")
            raise
        
        try:
            self.extractor = LandmarkExtractorTask()
            print("✅ LandmarkExtractorTask initialized")
        except Exception as e:
            print(f"❌ LandmarkExtractorTask failed: {e}")
            raise
        
        try:
            # Pass training_dir as the output directory (no separate recording output)
            self.recorder = SequenceRecorder(RECORDING_CONFIG, self.training_dir)
            self.recorder.set_classes(CLASSES)
            print(f"✅ SequenceRecorder initialized with classes: {CLASSES}")
        except Exception as e:
            print(f"❌ SequenceRecorder failed: {e}")
            raise
        
        try:
            self.display = PreviewDisplay(RECORDING_CONFIG, INSTRUCTIONS)
            print("✅ PreviewDisplay initialized")
        except Exception as e:
            print(f"❌ PreviewDisplay failed: {e}")
            raise
        
        # State
        self.timestamp = 0
        self.frame_count = 0
        self.recording_start_time = 0
        self.save_message = ""
        self.save_message_time = 0
        
        # Continuous recording tracking
        self.last_saved_count = 0
        self.sequences_saved_in_session = 0
        self.recorder.continuous_mode = True
        
        # Show existing file counts
        print("\n📊 EXISTING TRAINING DATA:")
        for class_name in CLASSES:
            class_dir = self.training_dir / class_name
            if class_dir.exists():
                count = len(list(class_dir.glob("*.npy")))
                print(f"   {class_name}: {count} sequences")
            else:
                print(f"   {class_name}: 0 sequences")
        
        print("\n✅ System ready!")
        print(f"\n📋 DATA FLOW:")
        print(f"   🎥 Camera → 🟢 {self.training_dir}")
        print("\n🎮 CONTROLS:")
        print("  SPACE - Pause/Resume recording")
        print("  N     - Next class")
        print("  P     - Previous class")
        print("  S     - Save manually")
        print("  C     - Toggle continuous mode")
        print("  ESC   - Exit")
        print("="*60)
        
        print("\n🔴 CONTINUOUS RECORDING MODE ENABLED")
        print("    Files are saved DIRECTLY to training/data/raw/")
        print("    Sequential numbering continues from existing files!")
    
    # ============= GET NEXT SEQUENCE NUMBER =============
    def get_next_sequence_number(self, class_name):
        """
        Get the next available sequence number for a class
        Checks ONLY training/data/raw/class_name/
        Continues numbering from the highest existing number
        """
        class_dir = self.training_dir / class_name
        max_num = 0
        
        if class_dir.exists():
            for f in class_dir.glob("*.npy"):
                try:
                    num = int(f.stem)
                    max_num = max(max_num, num)
                except ValueError:
                    # Handle files like "1_1.npy" or other formats
                    try:
                        num = int(f.stem.split('_')[0])
                        max_num = max(max_num, num)
                    except:
                        pass
        
        return max_num + 1
    
    # ============= SAVE DIRECTLY TO TRAINING FOLDER =============
    def save_sequence_to_training(self, sequence, class_name):
        """
        Save sequence DIRECTLY to training/data/raw/class_name/
        No intermediate recording/output folder
        """
        if sequence is None or len(sequence) != self.recorder.sequence_length:
            return None
        
        # Get next available sequence number
        next_num = self.get_next_sequence_number(class_name)
        filename = f"{next_num}.npy"
        
        # Create class directory if it doesn't exist
        class_dir = self.training_dir / class_name
        os.makedirs(class_dir, exist_ok=True)
        
        # Save path
        save_path = class_dir / filename
        
        # Handle existing files (just in case of race condition)
        if save_path.exists():
            counter = 1
            while save_path.exists():
                save_path = class_dir / f"{next_num}_{counter}.npy"
                counter += 1
        
        # Save the sequence
        np.save(save_path, sequence)
        
        # Count samples in training folder
        sample_count = len(list(class_dir.glob("*.npy")))
        
        return {
            'path': str(save_path),
            'class': class_name,
            'sample_count': sample_count,
            'sequence_number': next_num,
            'filename': save_path.name
        }
    
    def run(self):
        """Main recording loop - DIRECT SAVE MODE"""
        
        # Initialize camera
        self.camera.initialize()
        
        # Create window
        cv2.namedWindow('Sign Language Data Collection', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Sign Language Data Collection', 800, 600)
        
        # Auto-start recording immediately
        self.recorder.start_recording()
        self.recording_start_time = time.time()
        
        print("\n🔴 CONTINUOUS RECORDING MODE ACTIVE")
        print("    Files save DIRECTLY to training/data/raw/")
        print("    Press SPACE to pause/resume")
        print("    Press N/P to change class (recording continues)")
        print("    Press S to manually save current sequence")
        print("    Press C to toggle continuous mode")
        
        while True:
            # Read frame
            ret, frame = self.camera.read()
            if not ret:
                continue
            
            self.frame_count += 1
            self.timestamp += 33
            
            # Extract landmarks
            try:
                landmarks, results = self.extractor.extract(frame, self.timestamp)
            except Exception as e:
                print(f"❌ Landmark extraction failed: {e}")
                continue
            
            # Draw landmarks
            if RECORDING_CONFIG['show_landmarks'] and results:
                frame = self.extractor.draw_landmarks(frame, results)
            
            # Always add frame if recording
            if self.recorder.is_recording:
                # Check if we need to save and continue
                if len(self.recorder.current_sequence) >= self.recorder.sequence_length:
                    # Save current sequence
                    sequence = np.array(self.recorder.current_sequence[:self.recorder.sequence_length])
                    
                    # Save DIRECTLY to training folder
                    result = self.save_sequence_to_training(sequence, self.recorder.current_class)
                    
                    if result:
                        self.recorder.sequences_saved += 1
                        self.save_message = f"✅ Saved #{result['sequence_number']} - {result['class']}"
                        self.save_message_time = time.time()
                        print(f"\n✅ Saved: {result['filename']} → training/{result['class']}/")
                    
                    # Clear for next sequence, keep last frame for continuity
                    self.recorder.current_sequence = [landmarks]
                else:
                    # Add frame to current sequence
                    self.recorder.current_sequence.append(landmarks)
                
                # Update progress
                progress = len(self.recorder.current_sequence)
                saved = self.recorder.sequences_saved
                
                # Show save message on completion
                if progress == 0 and saved > self.last_saved_count:
                    self.save_message = f"✅ Saved sequence #{saved}"
                    self.save_message_time = time.time()
                    self.last_saved_count = saved
            
            # Get current stats from TRAINING folder only
            class_dir = self.training_dir / self.recorder.current_class
            sample_count = len(list(class_dir.glob("*.npy"))) if class_dir.exists() else 0
            target_count = self.recorder.samples_per_class
            current_class = self.recorder.current_class
            progress = len(self.recorder.current_sequence)
            
            # ============= CLEAN UI DRAWING =============
            h, w = frame.shape[:2]
            
            # TOP BAR (0-80px)
            cv2.rectangle(frame, (0, 0), (w, 80), (0, 0, 0), -1)
            
            # LEFT: Mode indicator
            if self.recorder.is_recording:
                mode_text = "🔴 DIRECT RECORD" if self.recorder.continuous_mode else "🔴 RECORDING"
                cv2.putText(frame, mode_text, (20, 35), 
                           cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 0, 255), 2)
            else:
                cv2.putText(frame, "⏸️ PAUSED", (20, 35),
                           cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 0), 2)
            
            # RIGHT: Class name
            cv2.putText(frame, "CLASS:", (w - 250, 35),
                       cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(frame, current_class, (w - 180, 35),
                       cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 255), 2)
            
            # TOP RIGHT CORNER: Sample count in TRAINING folder
            cv2.putText(frame, "TRAINING DATA:", (w - 250, 65),
                       cv2.FONT_HERSHEY_DUPLEX, 0.4, (200, 200, 200), 1)
            cv2.putText(frame, f"{sample_count}/{target_count}", (w - 100, 65),
                       cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 0), 2)
            
            # BOTTOM SECTION
            # Sequences saved counter
            saved_text = f"This session: {self.recorder.sequences_saved} sequences"
            cv2.putText(frame, saved_text, (20, h - 100),
                       cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 255, 0), 1)
            
            # Current sequence progress
            if self.recorder.is_recording:
                # Progress bar
                bar_x = 20
                bar_y = h - 70
                bar_w = w - 40
                bar_h = 12
                
                # Background
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
                
                # Progress fill
                if progress > 0:
                    progress_w = int(bar_w * (progress / self.recorder.sequence_length))
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + progress_w, bar_y + bar_h), (0, 255, 0), -1)
                
                # Progress text
                cv2.putText(frame, f"Current: {progress}/{self.recorder.sequence_length} frames", 
                          (bar_x, bar_y - 10),
                          cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1)
            
            # Save confirmation message
            if self.save_message and (time.time() - self.save_message_time) < 2:
                # Background
                cv2.rectangle(frame, (w//2 - 200, h - 130), (w//2 + 200, h - 90), (0, 0, 0), -1)
                cv2.rectangle(frame, (w//2 - 200, h - 130), (w//2 + 200, h - 90), (0, 255, 0), 1)
                
                text_size = cv2.getTextSize(self.save_message, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1)[0]
                text_x = w//2 - text_size[0]//2
                cv2.putText(frame, self.save_message, (text_x, h - 105),
                          cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 255, 0), 1)
            
            # FPS Counter
            fps = self.camera.get_fps()
            cv2.putText(frame, f"{fps:.1f} FPS", (w - 120, h - 20),
                       cv2.FONT_HERSHEY_DUPLEX, 0.4, (200, 200, 200), 1)
            
            # Recording indicator
            if self.recorder.is_recording:
                cv2.circle(frame, (w - 40, 30), 8, (0, 0, 255), -1)
                cv2.circle(frame, (w - 40, 30), 10, (255, 255, 255), 1)
            
            # Show frame
            cv2.imshow('Sign Language Data Collection', frame)
            
            # ============= KEY HANDLING =============
            key = cv2.waitKey(1) & 0xFF
            
            if key == 32:  # SPACE
                if self.recorder.is_recording:
                    self.recorder.is_recording = False
                    print("\n⏸️ Recording PAUSED")
                else:
                    self.recorder.start_recording()
                    print("\n🔴 Recording RESUMED")
            
            elif key == ord('n') or key == ord('N'):
                new_class = self.recorder.next_class()
                print(f"\n➡️ Switched to class: {new_class}")
                
                # Show current count for this class
                class_dir = self.training_dir / new_class
                if class_dir.exists():
                    count = len(list(class_dir.glob("*.npy")))
                    print(f"   📊 Training folder: {count} sequences")
                
                self.recorder.sequences_saved = 0
                self.save_message = f"Switched to {new_class}"
                self.save_message_time = time.time()
            
            elif key == ord('p') or key == ord('P'):
                new_class = self.recorder.previous_class()
                print(f"\n⬅️ Switched to class: {new_class}")
                
                # Show current count for this class
                class_dir = self.training_dir / new_class
                if class_dir.exists():
                    count = len(list(class_dir.glob("*.npy")))
                    print(f"   📊 Training folder: {count} sequences")
                
                self.recorder.sequences_saved = 0
                self.save_message = f"Switched to {new_class}"
                self.save_message_time = time.time()
            
            elif key == ord('s') or key == ord('S'):
                # Manual save
                if len(self.recorder.current_sequence) > 0:
                    sequence = np.array(self.recorder.current_sequence)
                    
                    # Pad if needed
                    if sequence.shape[0] < self.recorder.sequence_length:
                        pad_len = self.recorder.sequence_length - sequence.shape[0]
                        pad = np.zeros((pad_len, sequence.shape[1]))
                        sequence = np.vstack([sequence, pad])
                    elif sequence.shape[0] > self.recorder.sequence_length:
                        sequence = sequence[:self.recorder.sequence_length]
                    
                    # Save DIRECTLY to training folder
                    result = self.save_sequence_to_training(sequence, self.recorder.current_class)
                    
                    if result:
                        self.recorder.sequences_saved += 1
                        self.save_message = f"✅ Manually saved #{result['sequence_number']}"
                        self.save_message_time = time.time()
                        print(f"\n💾 Manually saved: {result['filename']} → training/{result['class']}/")
            
            elif key == ord('c') or key == ord('C'):
                # Toggle continuous mode
                mode = self.recorder.toggle_continuous_mode()
                status = "ON" if mode else "OFF"
                print(f"\n🔄 Continuous recording mode: {status}")
                self.save_message = f"Continuous mode: {status}"
                self.save_message_time = time.time()
            
            elif key == ord('r') or key == ord('R'):
                # Reset counter
                self.recorder.sequences_saved = 0
                print("\n🔄 Reset session counter")
            
            elif key == 27:  # ESC
                print("\n👋 Exiting...")
                break
        
        # Cleanup
        self.camera.release()
        self.extractor.close()
        cv2.destroyAllWindows()
        
        # Summary
        print("\n" + "="*60)
        print("📊 FINAL RECORDING SUMMARY")
        print("="*60)
        print(f"\n📁 Training data location: {self.training_dir}")
        print()
        
        total = 0
        for class_name in CLASSES:
            class_dir = self.training_dir / class_name
            if class_dir.exists():
                count = len(list(class_dir.glob("*.npy")))
                total += count
                print(f"   {class_name}: {count} sequences")
            else:
                print(f"   {class_name}: 0 sequences")
        
        print("-"*60)
        print(f"   TOTAL: {total} sequences")
        print("="*60)
        print("\n✅ Next step: cd ../training && python train.py")
        print("="*60)

def main():
    try:
        recorder = DataRecorder()
        recorder.run()
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()