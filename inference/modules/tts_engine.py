"""
Text-to-Speech Module - Inference only
Async TTS with fallback
"""

import threading
import queue
import time

class TTSEngine:
    def __init__(self):
        self.engine = None
        self.available = False
        self._initialize()
        
        # Async queue
        self.speech_queue = queue.Queue()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()
        
    def _initialize(self):
        """Initialize TTS engine"""
        try:
            import pyttsx3
            self.engine = pyttsx3.init()
            self.engine.setProperty('rate', 150)
            self.engine.setProperty('volume', 0.9)
            self.available = True
            print("✅ TTS Engine initialized")
        except ImportError:
            print("⚠️ pyttsx3 not installed. TTS disabled.")
        except Exception as e:
            print(f"⚠️ TTS initialization failed: {e}")
    
    def _worker(self):
        """Background TTS worker"""
        while True:
            try:
                text = self.speech_queue.get()
                if text is None:
                    break
                
                if self.available and self.engine:
                    self.engine.say(text)
                    self.engine.runAndWait()
                else:
                    # Console fallback
                    print(f"🔊 [{time.strftime('%H:%M:%S')}] {text}")
                
                self.speech_queue.task_done()
            except Exception as e:
                print(f"TTS error: {e}")
    
    def speak(self, text):
        """Non-blocking speak"""
        if text and text != "NO_SIGN":
            self.speech_queue.put(text)
    
    def close(self):
        self.speech_queue.put(None)
        self.thread.join(timeout=1.0)