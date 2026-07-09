import os
import wave
import math
import struct
import threading
import time

# Try to import pygame for sound; if it fails, we fall back to Windows' built-in winsound
HAS_PYGAME = False
try:
    import pygame
    HAS_PYGAME = True
except ImportError:
    pass

# Try to import winsound for Windows fallback
HAS_WINSOUND = False
try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    pass

# Try to import pyttsx3 for TTS warnings
HAS_PYTTSX3 = False
try:
    import pyttsx3
    HAS_PYTTSX3 = True
except ImportError:
    pass

def generate_default_alarm_wav(file_path):
    """
    Generates a synthetic 2.0-second sweeping frequency siren sound WAV file.
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    sample_rate = 44100
    duration = 2.0  # seconds
    num_samples = int(sample_rate * duration)
    
    with wave.open(file_path, 'wb') as wav_file:
        wav_file.setnchannels(1)      # Mono
        wav_file.setsampwidth(2)      # 2 bytes (16-bit)
        wav_file.setframerate(sample_rate)
        
        # Frequency sweep from 600Hz to 1200Hz back and forth
        for i in range(num_samples):
            t = float(i) / sample_rate
            # Dynamic frequency modulation (siren sweep)
            freq = 900 + 300 * math.sin(2 * math.pi * 1.5 * t)
            # Generate sine wave sample
            sample = int(32767 * math.sin(2 * math.pi * freq * t))
            # Package sample as 16-bit signed integer
            data = struct.pack('<h', sample)
            wav_file.writeframesraw(data)

class AlarmSystem:
    def __init__(self, alarm_wav_path=None):
        if alarm_wav_path is None:
            # Default location
            current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.alarm_wav_path = os.path.join(current_dir, 'alarm', 'alarm.wav')
        else:
            self.alarm_wav_path = alarm_wav_path
            
        # Ensure alarm file exists
        if not os.path.exists(self.alarm_wav_path):
            print(f"[AlarmSystem] Wave file not found. Generating default alarm sound at: {self.alarm_wav_path}")
            generate_default_alarm_wav(self.alarm_wav_path)
            
        # Initialize Pygame Mixer if available
        self.mixer_initialized = False
        if HAS_PYGAME:
            try:
                pygame.mixer.init()
                self.mixer_initialized = True
                print("[AlarmSystem] Pygame mixer initialized successfully.")
            except Exception as e:
                print(f"[AlarmSystem] Failed to initialize Pygame Mixer (will try winsound fallback): {e}")
        
        if not self.mixer_initialized:
            if HAS_WINSOUND:
                print("[AlarmSystem] Pygame mixer unavailable. Using Windows winsound fallback.")
            else:
                print("[AlarmSystem] WARNING: No sound library (pygame or winsound) is available!")
                
        self.siren_playing = False
        self.voice_active = False
        self.voice_cooldown = 4.0  # Seconds between voice alerts
        self.last_voice_time = 0
        self.voice_lock = threading.Lock()
        self.siren_thread = None
        
    def start_siren(self):
        """
        Starts playing the siren alarm in a loop on a background thread.
        """
        if self.siren_playing:
            return
            
        self.siren_playing = True
        
        def play_loop():
            # Method 1: Pygame Mixer
            if self.mixer_initialized:
                try:
                    pygame.mixer.music.load(self.alarm_wav_path)
                    pygame.mixer.music.play(-1)  # -1 means loop indefinitely
                    while self.siren_playing:
                        time.sleep(0.1)
                    pygame.mixer.music.stop()
                    return
                except Exception as e:
                    print(f"[AlarmSystem] Error playing siren sound in Pygame: {e}. Falling back to winsound.")
            
            # Method 2: Winsound Fallback (Windows only, blocks if not async, but we use flags for async loop)
            if HAS_WINSOUND:
                try:
                    # SND_FILENAME: Play WAV file, SND_LOOP: Loop, SND_ASYNC: Run in background
                    flags = winsound.SND_FILENAME | winsound.SND_LOOP | winsound.SND_ASYNC
                    winsound.PlaySound(self.alarm_wav_path, flags)
                    while self.siren_playing:
                        time.sleep(0.1)
                    # Stop sound
                    winsound.PlaySound(None, winsound.SND_PURGE)
                    return
                except Exception as e:
                    print(f"[AlarmSystem] Error playing siren sound in winsound: {e}")
            
            print("[AlarmSystem] Error: Cannot play siren sound (no available audio backend).")
            self.siren_playing = False

        self.siren_thread = threading.Thread(target=play_loop, daemon=True)
        self.siren_thread.start()
        print("[AlarmSystem] Siren alarm started.")

    def stop_siren(self):
        """
        Stops the loop of the siren.
        """
        if not self.siren_playing:
            return
        self.siren_playing = False
        print("[AlarmSystem] Siren alarm stopped.")

    def trigger_voice_alert(self, text_message="Wake Up! Driver is Sleeping!"):
        """
        Plays a text-to-speech voice alert. Uses a cooldown to avoid overlap.
        """
        current_time = time.time()
        with self.voice_lock:
            if self.voice_active or (current_time - self.last_voice_time < self.voice_cooldown):
                return
            self.voice_active = True
            self.last_voice_time = current_time

        def speak():
            if HAS_PYTTSX3:
                try:
                    # Initialize pyttsx3 in the thread itself to prevent COM errors
                    engine = pyttsx3.init()
                    engine.setProperty('rate', 160)    # Speed of speech
                    engine.setProperty('volume', 1.0)  # Volume level
                    engine.say(text_message)
                    engine.runAndWait()
                except Exception as e:
                    print(f"[AlarmSystem] TTS Voice alert error: {e}")
            else:
                # Fallback: simple console beep or print if TTS not available
                print(f"[AlarmSystem] TTS alert (Speech unavailable): '{text_message}'")
                if HAS_WINSOUND:
                    try:
                        # Frequency 1000Hz, duration 500ms
                        winsound.Beep(1000, 500)
                    except Exception:
                        pass
            
            with self.voice_lock:
                self.voice_active = False

        threading.Thread(target=speak, daemon=True).start()
        print(f"[AlarmSystem] Voice alert triggered: '{text_message}'")
        
    def stop_all(self):
        """
        Shuts down all alerts.
        """
        self.stop_siren()
        # Voice alert will exit naturally at the end of speech

