import os
import time
import threading
import collections
import queue
import csv
import subprocess
import sys
from datetime import datetime
from http import HTTPStatus

try:
    import cv2
except ImportError:  # pragma: no cover - optional dependency for desktop runtime
    cv2 = None

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional dependency for desktop runtime
    np = None

try:
    import tkinter as tk
    from tkinter import ttk, messagebox
except ImportError:  # pragma: no cover - optional dependency for server/runtime environments
    tk = None
    ttk = None
    messagebox = None

try:
    from PIL import Image, ImageTk
except ImportError:  # pragma: no cover - optional dependency for desktop runtime
    Image = None
    ImageTk = None

# Import utility modules
try:
    from utils.ear import calculate_ear
    from utils.mar import calculate_mar
    from utils.face_utils import (
        get_landmark_points,
        crop_region,
        estimate_head_pose,
        project_head_direction,
        RIGHT_EYE_INDICES,
        LEFT_EYE_INDICES,
        INNER_LIP_INDICES
    )
    from utils.alarm import AlarmSystem
except Exception:  # pragma: no cover - allows import for simple Vercel entrypoint checks
    calculate_ear = None
    calculate_mar = None
    get_landmark_points = None
    crop_region = None
    estimate_head_pose = None
    project_head_direction = None
    RIGHT_EYE_INDICES = ()
    LEFT_EYE_INDICES = ()
    INNER_LIP_INDICES = ()
    AlarmSystem = None

# Attempt imports for deep learning components
HAS_TENSORFLOW = False
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    HAS_TENSORFLOW = True
except ImportError:
    pass

# Try to import mediapipe and its new Tasks API
HAS_MEDIAPIPE = False
try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    HAS_MEDIAPIPE = True
except ImportError:
    pass


class DrowsinessDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI-Powered Driver Drowsiness Detection System")
        self.root.geometry("1280x820")
        self.root.configure(bg="#0F172A")  # Tailwind slate-900
        
        # Apply style configurations
        self.style = ttk.Style()
        self.style.theme_use("clam")
        
        # System states & parameters
        self.camera_running = False
        self.use_cnn_mode = tk.BooleanVar(value=False)
        self.sound_enabled = tk.BooleanVar(value=True)
        self.sms_simulation_enabled = tk.BooleanVar(value=True)
        
        # Thresholds (calibratable)
        self.ear_threshold = tk.DoubleVar(value=0.22)
        self.mar_threshold = tk.DoubleVar(value=0.50)
        self.head_pose_yaw_threshold = 28.0   # Looking left/right
        self.head_pose_pitch_threshold = 18.0  # Looking down
        
        # Tracking metrics
        self.blink_count = 0
        self.yawn_count = 0
        self.fatigue_score = 0.0  # Range: 0 to 100
        self.driver_status = "System Ready"
        self.fps = 0.0
        
        # Temporal tracking (durations + transitions)
        self.eyes_closed_start = None
        self.yawn_start = None
        self.distracted_start = None

        # Event-based gating to prevent repeated alarms/spam
        self.sleep_event_active = False
        self.sleep_event_start_time = None
        self.last_sleep_alert_time = 0.0

        self.yawn_event_active = False
        self.last_yawn_event_time = 0.0

        self.distracted_event_active = False
        self.last_distracted_voice_time = 0.0

        
        # Model placeholders
        self.eye_model = None
        self.yawn_model = None
        self.models_loaded = False
        
        # Initialize alerts
        self.alarm_system = AlarmSystem()

        # Adaptive and startup calibration options
        self.auto_calibrate_on_start = tk.BooleanVar(value=False)
        self.adaptive_threshold_enabled = tk.BooleanVar(value=False)
        # Rolling window of recent EAR values for adaptive thresholding
        self.ear_history = collections.deque(maxlen=200)
        # Session analytics accumulators
        self.session_start_time = None
        self.session_ear_sum = 0.0
        self.session_mar_sum = 0.0
        self.session_sample_count = 0
        # Shutdown flag prevents callbacks from using destroyed widgets
        self.shutting_down = False
        
        # Communication queue between video thread and GUI
        self.result_queue = queue.Queue(maxsize=3)
        self.video_thread = None
        
        # Set up CSV Logger
        self.csv_log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trip_history.csv")
        self.init_csv_log()
        
        # Check and download face landmarker task model
        self.face_landmarker_path = None
        if HAS_MEDIAPIPE:
            self.face_landmarker_path = self.download_face_landmarker_task()
        
        # Build UI layout
        self.setup_ui()
        
        # Attempt to load CNN models if TensorFlow is present
        self.load_cnn_models()
        
        # Start GUI update cycle
        self.gui_update_loop()
        
        # Log initialization info
        self.log_event("System initialized.")
        if not HAS_MEDIAPIPE:
            self.log_event("WARNING: MediaPipe not found! Face landmark detection will not work.")
            messagebox.showerror("Error", "MediaPipe is not installed. Please install requirements.")
        if not HAS_TENSORFLOW:
            self.log_event("TensorFlow not found. CNN classification disabled. Fallback to Geometric Mode.")
            
    def download_face_landmarker_task(self):
        """Downloads face_landmarker.task model file if missing."""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(base_dir, "models")
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, "face_landmarker.task")
        
        if not os.path.exists(model_path):
            self.log_event("Downloading face_landmarker.task (5.6MB) from Google storage...")
            import urllib.request
            url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            try:
                urllib.request.urlretrieve(url, model_path)
                self.log_event("Model face_landmarker.task downloaded successfully.")
            except Exception as e:
                self.log_event(f"Error downloading face landmarker model: {e}")
        return model_path

    def init_csv_log(self):
        """Initializes the CSV logging file if it doesn't exist."""
        if not os.path.exists(self.csv_log_path):
            with open(self.csv_log_path, mode="w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["Timestamp", "EventType", "FatigueScore", "EAR", "MAR", "Details"])
                
    def log_event(self, text, event_type="INFO", write_to_csv=False, ear=0.0, mar=0.0):
        """Helper to append messages to the console and optionally to CSV."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        full_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_text = f"[{timestamp}] [{event_type}] {text}\n"
        
        # Insert to GUI Console text box
        self.console_box.configure(state="normal")
        self.console_box.insert(tk.END, log_text)
        self.console_box.see(tk.END)
        self.console_box.configure(state="disabled")
        
        if write_to_csv:
            try:
                with open(self.csv_log_path, mode="a", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow([full_timestamp, event_type, f"{self.fatigue_score:.1f}", f"{ear:.2f}", f"{mar:.2f}", text])
            except Exception as e:
                print(f"Error writing to CSV: {e}")

    def load_cnn_models(self):
        """Loads eye and yawn CNN Keras models from models/ directory."""
        if not HAS_TENSORFLOW:
            self.models_loaded = False
            self.cnn_status_label.configure(text="Disabled (No TensorFlow)", foreground="#F59E0B")
            if hasattr(self, "cnn_toggle"):
                self.cnn_toggle.configure(state=tk.DISABLED)
            if hasattr(self, "train_models_btn"):
                self.train_models_btn.configure(state=tk.DISABLED, bg="#475569")
            return
            
        base_dir = os.path.dirname(os.path.abspath(__file__))
        eye_path = os.path.join(base_dir, "models", "eye_model.h5")
        yawn_path = os.path.join(base_dir, "models", "yawn_model.h5")
        
        if os.path.exists(eye_path) and os.path.exists(yawn_path):
            try:
                self.log_event("Loading CNN models from disk...")
                self.eye_model = load_model(eye_path)
                self.yawn_model = load_model(yawn_path)
                self.models_loaded = True
                self.log_event("CNN models loaded successfully!")
                self.cnn_status_label.configure(text="Loaded", foreground="#10B981")
            except Exception as e:
                self.log_event(f"Error loading models: {e}. Defaulting to Geometric Mode.")
                self.cnn_status_label.configure(text="Error", foreground="#F43F5E")
                if hasattr(self, "cnn_toggle"):
                    self.cnn_toggle.configure(state=tk.DISABLED)
                self.use_cnn_mode.set(False)
                self.models_loaded = False
        else:
            self.log_event("CNN model files not found in models/ folder. Defaulting to Geometric Mode.")
            self.cnn_status_label.configure(text="Not Found", foreground="#F59E0B")
            if hasattr(self, "cnn_toggle"):
                self.cnn_toggle.configure(state=tk.NORMAL)
            self.set_train_button_state(True)
            self.use_cnn_mode.set(False)
            self.models_loaded = False

    def draw_rounded_rect(self, canvas, x1, y1, x2, y2, radius=12, **kwargs):
        """Draws a rounded rectangle on a Tkinter canvas."""
        points = [
            x1 + radius, y1,
            x1 + radius, y1,
            x2 - radius, y1,
            x2 - radius, y1,
            x2, y1,
            x2, y1 + radius,
            x2, y1 + radius,
            x2, y2 - radius,
            x2, y2 - radius,
            x2, y2,
            x2 - radius, y2,
            x2 - radius, y2,
            x1 + radius, y2,
            x1 + radius, y2,
            x1, y2,
            x1, y2 - radius,
            x1, y2 - radius,
            x1, y1 + radius,
            x1, y1 + radius,
            x1, y1
        ]
        return canvas.create_polygon(points, **kwargs, smooth=True)

    def set_train_button_state(self, enabled: bool):
        """Enable or disable the Train CNN Models button."""
        if not hasattr(self, "train_models_btn"):
            return
        if enabled:
            self.train_models_btn.configure(state=tk.NORMAL, bg="#2563EB")
        else:
            self.train_models_btn.configure(state=tk.DISABLED, bg="#475569")

    def update_training_status_ui(self, status: str, progress: int):
        """Update the training progress UI elements."""
        if hasattr(self, "train_status_label"):
            self.train_status_label.configure(text=f"Training status: {status}")
        if hasattr(self, "train_progress"):
            self.train_progress['value'] = max(0, min(100, progress))

    def train_models(self):
        """Launches CNN training for eye and yawn models in a background thread."""
        if not HAS_TENSORFLOW:
            messagebox.showerror("TensorFlow Required", "TensorFlow is not installed. CNN training cannot proceed.")
            return
        if self.camera_running:
            messagebox.showwarning("Camera Active", "Stop the camera before training models.")
            return
        self.set_train_button_state(False)
        self.log_event("Starting CNN training. This may take several minutes.", "TRAIN")
        threading.Thread(target=self._train_models_thread, daemon=True).start()

    def _train_models_thread(self):
        def run_training_script(script_path, stage_index, total_stages):
            base_dir = os.path.dirname(os.path.abspath(__file__))
            full_path = os.path.join(base_dir, script_path)
            python_executable = sys.executable if sys.executable else "python"
            self.root.after(0, self.update_training_status_ui, f"Running {os.path.basename(script_path)}", int((stage_index - 1) / total_stages * 100))
            result = subprocess.run(
                [python_executable, full_path],
                capture_output=True,
                text=True
            )
            return result.returncode, result.stdout, result.stderr

        self.root.after(0, self.update_training_status_ui, "Starting training", 0)
        eye_code, eye_out, eye_err = run_training_script(os.path.join("training", "train_eye.py"), 1, 2)
        self.root.after(0, self.update_training_status_ui, "Eye model complete", 50)
        yawn_code, yawn_out, yawn_err = run_training_script(os.path.join("training", "train_yawn.py"), 2, 2)
        self.root.after(0, self.update_training_status_ui, "Yawn model complete", 100)
        self.root.after(0, self._on_training_complete, eye_code, yawn_code, eye_err, yawn_err)

    def _on_training_complete(self, eye_code, yawn_code, eye_err, yawn_err):
        self.log_event("Eye model training completed." if eye_code == 0 else "Eye model training failed.", "TRAIN")
        if eye_err:
            self.log_event(eye_err, "ERROR")

        self.log_event("Yawn model training completed." if yawn_code == 0 else "Yawn model training failed.", "TRAIN")
        if yawn_err:
            self.log_event(yawn_err, "ERROR")

        if eye_code == 0 and yawn_code == 0:
            self.log_event("CNN model training finished successfully. Reloading models.", "TRAIN")
            self.load_cnn_models()
            messagebox.showinfo("Training Complete", "CNN models have been trained and saved to models/.")
            self.update_training_status_ui("Complete", 100)
        else:
            self.update_training_status_ui("Error", 0)
            messagebox.showerror("Training Error", "One or more CNN training scripts failed. Check the event log for details.")
        self.set_train_button_state(True)

    def setup_ui(self):
        """Builds the comprehensive GUI layout."""
        # Top Header Bar
        header_frame = tk.Frame(self.root, bg="#1E293B", height=70)
        header_frame.pack(fill=tk.X, side=tk.TOP)
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(
            header_frame, 
            text="AI-POWERED DRIVER DROWSINESS DETECTION SYSTEM", 
            font=("Outfit", 18, "bold"), 
            bg="#1E293B", 
            fg="#F8FAFC"
        )
        title_label.pack(side=tk.LEFT, padx=20, pady=15)
        
        subtitle_label = tk.Label(
            header_frame, 
            text="COMPUTER VISION LAB", 
            font=("Outfit", 10, "bold"), 
            bg="#1E293B", 
            fg="#6366F1"
        )
        subtitle_label.pack(side=tk.RIGHT, padx=20, pady=20)

        # Main content area
        main_content = tk.Frame(self.root, bg="#0F172A")
        main_content.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        # Left Column (Video canvas + controls)
        left_col = tk.Frame(main_content, bg="#0F172A", width=700)
        left_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Video Frame Container
        self.video_container = tk.Canvas(left_col, bg="#1E293B", highlightthickness=2, highlightbackground="#334155")
        self.video_container.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Initial Placeholder inside video container
        self.draw_placeholder()

        # Camera Controls Panel
        controls_panel = tk.Frame(left_col, bg="#1E293B", height=100)
        controls_panel.pack(fill=tk.X, padx=5, pady=5)
        controls_panel.pack_propagate(False)
        
        self.start_btn = tk.Button(
            controls_panel, 
            text="START CAMERA", 
            command=self.start_camera,
            font=("Inter", 11, "bold"), 
            bg="#10B981", 
            fg="white", 
            activebackground="#059669", 
            activeforeground="white",
            relief=tk.FLAT, 
            padx=15, 
            pady=10
        )
        self.start_btn.pack(side=tk.LEFT, padx=15, pady=25)

        self.stop_btn = tk.Button(
            controls_panel, 
            text="STOP CAMERA", 
            command=self.stop_camera,
            state=tk.DISABLED,
            font=("Inter", 11, "bold"), 
            bg="#F43F5E", 
            fg="white", 
            activebackground="#E11D48", 
            activeforeground="white",
            relief=tk.FLAT, 
            padx=15, 
            pady=10
        )
        self.stop_btn.pack(side=tk.LEFT, padx=5, pady=25)

        self.calibrate_btn = tk.Button(
            controls_panel, 
            text="CALIBRATE FACE", 
            command=self.calibrate_driver,
            font=("Inter", 10, "bold"), 
            bg="#475569", 
            fg="white", 
            activebackground="#334155", 
            relief=tk.FLAT, 
            padx=12, 
            pady=10
        )
        self.calibrate_btn.pack(side=tk.LEFT, padx=15, pady=25)

        # Mode configuration inside camera controls
        mode_frame = tk.LabelFrame(controls_panel, text="State Mode", font=("Inter", 8, "bold"), bg="#1E293B", fg="#94A3B8")
        mode_frame.pack(side=tk.RIGHT, padx=15, pady=10, fill=tk.Y)
        
        self.cnn_toggle = tk.Checkbutton(
            mode_frame, 
            text="Use CNN Classifier", 
            variable=self.use_cnn_mode, 
            command=self.toggle_mode,
            bg="#1E293B", 
            fg="#F8FAFC", 
            selectcolor="#0F172A", 
            activebackground="#1E293B", 
            activeforeground="#F8FAFC",
            font=("Inter", 9)
        )
        self.cnn_toggle.pack(anchor=tk.W, padx=8, pady=2)
        
        self.train_models_btn = tk.Button(
            mode_frame,
            text="Train CNN Models",
            command=self.train_models,
            font=("Inter", 8, "bold"),
            bg="#2563EB",
            fg="white",
            activebackground="#1D4ED8",
            relief=tk.FLAT,
            padx=10,
            pady=6
        )
        self.train_models_btn.pack(anchor=tk.W, padx=8, pady=(4, 4))

        self.train_progress = ttk.Progressbar(mode_frame, mode="determinate", maximum=100, value=0, length=180)
        self.train_progress.pack(anchor=tk.W, padx=8, pady=(0, 4))

        self.train_status_label = tk.Label(mode_frame, text="Training status: Idle", font=("Inter", 7), bg="#1E293B", fg="#94A3B8")
        self.train_status_label.pack(anchor=tk.W, padx=8, pady=(0, 8))
        
        cnn_status_label_text = tk.Label(mode_frame, text="TensorFlow Model: ", font=("Inter", 8), bg="#1E293B", fg="#94A3B8")
        cnn_status_label_text.pack(side=tk.LEFT, padx=8, pady=2)
        
        self.cnn_status_label = tk.Label(mode_frame, text="Checking...", font=("Inter", 8, "bold"), bg="#1E293B", fg="#F59E0B")
        self.cnn_status_label.pack(side=tk.LEFT, pady=2)

        # Right Column (Stats panel)
        right_col = tk.Frame(main_content, bg="#0F172A", width=460)
        right_col.pack(side=tk.RIGHT, fill=tk.BOTH, padx=5)
        right_col.pack_propagate(False)

        # 1. Driver Status Display Card
        self.status_card = tk.Canvas(right_col, bg="#1E293B", height=90, highlightthickness=0)
        self.status_card.pack(fill=tk.X, pady=5)
        self.draw_status_card_bg("#1E293B")
        
        # Labels on status card
        self.status_title_text = self.status_card.create_text(
            20, 25, anchor="w", text="DRIVER MONITORING STATUS", font=("Outfit", 9, "bold"), fill="#94A3B8"
        )
        self.status_value_text = self.status_card.create_text(
            20, 55, anchor="w", text="System Ready", font=("Outfit", 20, "bold"), fill="#38BDF8"
        )

        # 2. Metrics Frame (EAR, MAR, Fatigue Score)
        metrics_frame = tk.Frame(right_col, bg="#1E293B")
        metrics_frame.pack(fill=tk.X, pady=5, ipady=10)
        
        metrics_title = tk.Label(
            metrics_frame, text="BIOMETRIC PERFORMANCE TELEMETRY", font=("Outfit", 9, "bold"), bg="#1E293B", fg="#94A3B8"
        )
        metrics_title.pack(anchor=tk.W, padx=15, pady=8)
        
        # EAR Widget
        ear_row = tk.Frame(metrics_frame, bg="#1E293B")
        ear_row.pack(fill=tk.X, padx=15, pady=4)
        tk.Label(ear_row, text="Eye Aspect Ratio (EAR):", font=("Inter", 9), bg="#1E293B", fg="#F8FAFC").pack(side=tk.LEFT)
        self.ear_val_label = tk.Label(ear_row, text="0.00", font=("Inter", 10, "bold"), bg="#1E293B", fg="#38BDF8")
        self.ear_val_label.pack(side=tk.RIGHT)
        
        self.ear_canvas = tk.Canvas(metrics_frame, bg="#334155", height=12, highlightthickness=0)
        self.ear_canvas.pack(fill=tk.X, padx=15, pady=2)
        self.update_horizontal_bar(self.ear_canvas, 0.0, 0.5, "#38BDF8")
        
        # MAR Widget
        mar_row = tk.Frame(metrics_frame, bg="#1E293B")
        mar_row.pack(fill=tk.X, padx=15, pady=6)
        tk.Label(mar_row, text="Mouth Aspect Ratio (MAR):", font=("Inter", 9), bg="#1E293B", fg="#F8FAFC").pack(side=tk.LEFT)
        self.mar_val_label = tk.Label(mar_row, text="0.00", font=("Inter", 10, "bold"), bg="#1E293B", fg="#38BDF8")
        self.mar_val_label.pack(side=tk.RIGHT)
        
        self.mar_canvas = tk.Canvas(metrics_frame, bg="#334155", height=12, highlightthickness=0)
        self.mar_canvas.pack(fill=tk.X, padx=15, pady=2)
        self.update_horizontal_bar(self.mar_canvas, 0.0, 1.0, "#38BDF8")

        # Fatigue Gauge (Radial representation simulated on canvas)
        gauge_row = tk.Frame(metrics_frame, bg="#1E293B")
        gauge_row.pack(fill=tk.X, padx=15, pady=10)
        
        self.gauge_canvas = tk.Canvas(gauge_row, bg="#1E293B", width=120, height=120, highlightthickness=0)
        self.gauge_canvas.pack(side=tk.LEFT, padx=10)
        self.draw_radial_gauge(0.0)
        
        gauge_info = tk.Frame(gauge_row, bg="#1E293B")
        gauge_info.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        tk.Label(gauge_info, text="FATIGUE SCORE", font=("Outfit", 12, "bold"), bg="#1E293B", fg="#F8FAFC").pack(anchor=tk.W)
        tk.Label(gauge_info, text="Increases with yawns,\nclosed eyes & distraction.", font=("Inter", 8), bg="#1E293B", fg="#94A3B8", justify=tk.LEFT).pack(anchor=tk.W, pady=4)
        self.fatigue_desc_label = tk.Label(gauge_info, text="STATUS: EXCELLENT", font=("Inter", 9, "bold"), bg="#1E293B", fg="#10B981")
        self.fatigue_desc_label.pack(anchor=tk.W)

        # 3. Counters Grid Panel
        counters_frame = tk.Frame(right_col, bg="#1E293B")
        counters_frame.pack(fill=tk.X, pady=5)
        
        # Grid columns configuration
        counters_frame.columnconfigure(0, weight=1)
        counters_frame.columnconfigure(1, weight=1)
        counters_frame.columnconfigure(2, weight=1)
        
        # Helper to create counter cards
        self.blink_card = self.create_counter_box(counters_frame, 0, "BLINK COUNT", "0", "#38BDF8")
        self.yawn_card = self.create_counter_box(counters_frame, 1, "YAWN COUNT", "0", "#F59E0B")
        self.head_pose_card = self.create_counter_box(counters_frame, 2, "HEAD POSE", "Forward", "#10B981")

        # 4. Settings & Thresholds sliders panel
        settings_frame = tk.Frame(right_col, bg="#1E293B")
        settings_frame.pack(fill=tk.X, pady=5, ipady=5)
        
        settings_title = tk.Label(
            settings_frame, text="CALIBRATION & ALERTS PANEL", font=("Outfit", 9, "bold"), bg="#1E293B", fg="#94A3B8"
        )
        settings_title.pack(anchor=tk.W, padx=15, pady=8)
        
        # EAR Threshold slider
        ear_s_frame = tk.Frame(settings_frame, bg="#1E293B")
        ear_s_frame.pack(fill=tk.X, padx=15, pady=2)
        tk.Label(ear_s_frame, text="EAR Sleep Threshold:", font=("Inter", 8), bg="#1E293B", fg="#E2E8F0").pack(side=tk.LEFT)
        self.ear_slider_lbl = tk.Label(ear_s_frame, text="0.22", font=("Inter", 8, "bold"), bg="#1E293B", fg="#6366F1")
        self.ear_slider_lbl.pack(side=tk.RIGHT)
        self.ear_scale = ttk.Scale(
            settings_frame, from_=0.10, to=0.35, variable=self.ear_threshold, command=self.update_sliders_values
        )
        self.ear_scale.pack(fill=tk.X, padx=15, pady=2)
        
        # MAR Threshold slider
        mar_s_frame = tk.Frame(settings_frame, bg="#1E293B")
        mar_s_frame.pack(fill=tk.X, padx=15, pady=2)
        tk.Label(mar_s_frame, text="MAR Yawn Threshold:", font=("Inter", 8), bg="#1E293B", fg="#E2E8F0").pack(side=tk.LEFT)
        self.mar_slider_lbl = tk.Label(mar_s_frame, text="0.50", font=("Inter", 8, "bold"), bg="#1E293B", fg="#6366F1")
        self.mar_slider_lbl.pack(side=tk.RIGHT)
        self.mar_scale = ttk.Scale(
            settings_frame, from_=0.30, to=0.80, variable=self.mar_threshold, command=self.update_sliders_values
        )
        self.mar_scale.pack(fill=tk.X, padx=15, pady=2)

        # Alert Switches Frame
        switches_frame = tk.Frame(settings_frame, bg="#1E293B")
        switches_frame.pack(fill=tk.X, padx=15, pady=10)
        
        sound_cb = tk.Checkbutton(
            switches_frame, text="Siren Alert", variable=self.sound_enabled, bg="#1E293B", fg="#F8FAFC",
            selectcolor="#0F172A", activebackground="#1E293B", activeforeground="#F8FAFC", font=("Inter", 8)
        )
        sound_cb.pack(side=tk.LEFT, padx=5)
        
        sms_cb = tk.Checkbutton(
            switches_frame, text="SMS & GPS Alert", variable=self.sms_simulation_enabled, bg="#1E293B", fg="#F8FAFC",
            selectcolor="#0F172A", activebackground="#1E293B", activeforeground="#F8FAFC", font=("Inter", 8)
        )
        sms_cb.pack(side=tk.LEFT, padx=15)

        # Auto-calibrate on start & Adaptive threshold options
        auto_cal_cb = tk.Checkbutton(
            switches_frame, text="Auto-calibrate on Start", variable=self.auto_calibrate_on_start,
            bg="#1E293B", fg="#F8FAFC", selectcolor="#0F172A", font=("Inter", 8)
        )
        auto_cal_cb.pack(side=tk.LEFT, padx=8)

        adaptive_cb = tk.Checkbutton(
            switches_frame, text="Adaptive EAR Threshold", variable=self.adaptive_threshold_enabled,
            bg="#1E293B", fg="#F8FAFC", selectcolor="#0F172A", font=("Inter", 8)
        )
        adaptive_cb.pack(side=tk.LEFT, padx=8)
        
        test_alert_btn = tk.Button(
            switches_frame, text="TEST ALARM", command=self.test_alarm_sound, font=("Inter", 8, "bold"),
            bg="#475569", fg="white", activebackground="#334155", relief=tk.FLAT, padx=8, pady=2
        )
        test_alert_btn.pack(side=tk.RIGHT, padx=5)

        # 5. Console & Event Logs Panel
        console_frame = tk.Frame(right_col, bg="#1E293B")
        console_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        console_lbl = tk.Label(
            console_frame, text="EVENT LOGGING CONSOLE", font=("Outfit", 9, "bold"), bg="#1E293B", fg="#94A3B8"
        )
        console_lbl.pack(anchor=tk.W, padx=15, pady=6)
        
        self.console_box = tk.Text(
            console_frame, bg="#0F172A", fg="#F1F5F9", font=("Consolas", 8),
            state="disabled", borderwidth=0, highlightthickness=1, highlightbackground="#334155"
        )
        self.console_box.pack(fill=tk.BOTH, expand=True, padx=15, pady=5)

        # Session Analytics Panel (live)
        analytics_frame = tk.Frame(right_col, bg="#0F172A")
        analytics_frame.pack(fill=tk.X, pady=(0,8))
        tk.Label(analytics_frame, text="SESSION ANALYTICS", font=("Outfit", 9, "bold"), bg="#0F172A", fg="#94A3B8").pack(anchor=tk.W, padx=15)
        self.analytics_runtime_label = tk.Label(analytics_frame, text="Runtime: 0s", font=("Inter", 8), bg="#0F172A", fg="#F8FAFC")
        self.analytics_runtime_label.pack(anchor=tk.W, padx=15)
        self.analytics_avg_ear_label = tk.Label(analytics_frame, text="Avg EAR: 0.00", font=("Inter", 8), bg="#0F172A", fg="#F8FAFC")
        self.analytics_avg_ear_label.pack(anchor=tk.W, padx=15)
        self.analytics_avg_mar_label = tk.Label(analytics_frame, text="Avg MAR: 0.00", font=("Inter", 8), bg="#0F172A", fg="#F8FAFC")
        self.analytics_avg_mar_label.pack(anchor=tk.W, padx=15)
        self.analytics_counts_label = tk.Label(analytics_frame, text=f"Blinks: {self.blink_count}  Yawns: {self.yawn_count}", font=("Inter", 8), bg="#0F172A", fg="#F8FAFC")
        self.analytics_counts_label.pack(anchor=tk.W, padx=15)

        # Export and Snapshots controls
        snap_btns = tk.Frame(analytics_frame, bg="#0F172A")
        snap_btns.pack(fill=tk.X, padx=15, pady=(6,0))
        export_btn = tk.Button(snap_btns, text="EXPORT SESSION REPORT", command=self.export_session_report, font=("Inter", 8, "bold"), bg="#2563EB", fg="white", relief=tk.FLAT, padx=8, pady=4)
        export_btn.pack(side=tk.LEFT)
        open_snaps_btn = tk.Button(snap_btns, text="OPEN SNAPSHOTS", command=self.open_snapshots_folder, font=("Inter", 8, "bold"), bg="#475569", fg="white", relief=tk.FLAT, padx=8, pady=4)
        open_snaps_btn.pack(side=tk.LEFT, padx=8)

    def widget_exists(self, widget):
        """Safely checks whether a widget still exists before using it."""
        try:
            return widget and widget.winfo_exists() == 1
        except tk.TclError:
            return False

    def draw_placeholder(self):
        """Draws a beautiful tech vector placeholder inside the video canvas when inactive."""
        if not self.widget_exists(self.video_container):
            return

        try:
            self.video_container.delete("all")
            self.video_container.update()
            w = self.video_container.winfo_width()
            h = self.video_container.winfo_height()
        except tk.TclError:
            return
        
        if w < 10 or h < 10:
            w, h = 680, 480  # Default values on start before layout render
            
        # Draw tech HUD ring
        cx, cy = w // 2, h // 2
        self.video_container.create_oval(cx-100, cy-100, cx+100, cy+100, outline="#334155", width=2)
        self.video_container.create_oval(cx-115, cy-115, cx+115, cy+115, outline="#475569", width=1, dash=(5, 5))
        self.video_container.create_oval(cx-40, cy-40, cx+40, cy+40, outline="#6366F1", width=1)
        
        # Center crosshairs
        self.video_container.create_line(cx-130, cy, cx-70, cy, fill="#475569", width=1)
        self.video_container.create_line(cx+70, cy, cx+130, cy, fill="#475569", width=1)
        self.video_container.create_line(cx, cy-130, cx, cy-70, fill="#475569", width=1)
        self.video_container.create_line(cx, cy+70, cx, cy+130, fill="#475569", width=1)
        
        self.video_container.create_text(
            cx, cy + 150, text="CAMERA INACTIVE", font=("Outfit", 12, "bold"), fill="#64748B", justify="center"
        )
        self.video_container.create_text(
            cx, cy + 175, text="Click 'START CAMERA' to begin driver monitoring", font=("Inter", 9), fill="#475569", justify="center"
        )

    def create_counter_box(self, parent, col, title, initial_val, text_color):
        """Creates a modern grid column metric display frame."""
        frame = tk.Frame(parent, bg="#1E293B", highlightthickness=1, highlightbackground="#334155")
        frame.grid(row=0, column=col, padx=8, pady=10, sticky="nsew")
        
        t_label = tk.Label(frame, text=title, font=("Inter", 8, "bold"), bg="#1E293B", fg="#94A3B8")
        t_label.pack(pady=(8, 2))
        
        v_label = tk.Label(frame, text=initial_val, font=("Outfit", 14, "bold"), bg="#1E293B", fg=text_color)
        v_label.pack(pady=(2, 10))
        
        return v_label

    def draw_status_card_bg(self, color):
        """Redraws status card canvas background with specific color (usually red on sleep)."""
        self.status_card.delete("bg")
        w = 460  # Approx card width
        h = 90   # Card height
        
        # Draw outer rounded box
        self.draw_rounded_rect(self.status_card, 0, 0, w, h, radius=12, fill=color, tags="bg")

    def set_status_ui(self, status, text_color, bg_color):
        """Updates driver monitoring status card text and background color."""
        self.driver_status = status
        self.status_card.itemconfig(self.status_value_text, text=status.upper(), fill=text_color)
        self.draw_status_card_bg(bg_color)
        
        # Re-raise text labels to be drawn on top of the newly drawn background
        self.status_card.tag_raise(self.status_title_text)
        self.status_card.tag_raise(self.status_value_text)

    def update_horizontal_bar(self, canvas, val, max_val, color):
        """Redraws a horizontal custom progress bar representing ear/mar."""
        if not self.widget_exists(canvas):
            return

        try:
            canvas.delete("all")
            canvas.update()
            w = canvas.winfo_width()
            h = canvas.winfo_height()
        except tk.TclError:
            return
        
        if w < 10:
            w = 430  # Fallback width
            
        # Draw background bar
        self.draw_rounded_rect(canvas, 0, 0, w, h, radius=h//2, fill="#1E293B")
        
        # Draw filled progress bar portion
        if max_val > 0:
            percentage = min(1.0, max(0.0, val / max_val))
            filled_w = int(w * percentage)
            if filled_w > 4:
                self.draw_rounded_rect(canvas, 0, 0, filled_w, h, radius=h//2, fill=color)

    def draw_radial_gauge(self, value):
        """Draws a beautiful circular fatigue gauge."""
        self.gauge_canvas.delete("all")
        
        # Base settings
        cx, cy = 60, 60
        r = 45
        
        # Arc configurations: gauge starts at 135 deg (bottom-left) and sweeps 270 deg (to bottom-right)
        start_angle = -225
        max_sweep = 270
        sweep = int((value / 100.0) * max_sweep)
        
        # 1. Base track circle
        self.gauge_canvas.create_arc(
            cx-r, cy-r, cx+r, cy+r, start=start_angle, extent=max_sweep,
            style=tk.ARC, outline="#334155", width=8
        )
        
        # Determine color of gauge pointer based on fatigue intensity
        if value < 40:
            color = "#10B981"  # Emerald
        elif value < 75:
            color = "#F59E0B"  # Amber
        else:
            color = "#F43F5E"  # Rose
            
        # 2. Filled track circle representing fatigue level
        if sweep > 0:
            self.gauge_canvas.create_arc(
                cx-r, cy-r, cx+r, cy+r, start=start_angle, extent=sweep,
                style=tk.ARC, outline=color, width=8
            )
            
        # 3. Inner text display
        self.gauge_canvas.create_text(
            cx, cy - 2, text=f"{int(value)}%", font=("Outfit", 14, "bold"), fill="#F8FAFC"
        )
        self.gauge_canvas.create_text(
            cx, cy + 18, text="FATIGUE", font=("Inter", 7, "bold"), fill="#94A3B8"
        )

    def update_sliders_values(self, *args):
        """Ensures labels reflect the changes made on settings sliders."""
        self.ear_slider_lbl.configure(text=f"{self.ear_threshold.get():.2f}")
        self.mar_slider_lbl.configure(text=f"{self.mar_threshold.get():.2f}")

    def toggle_mode(self):
        """Allows toggling CNN classifications, showing warning if TensorFlow is missing."""
        if self.use_cnn_mode.get() and not self.models_loaded:
            self.log_event("Cannot activate CNN Mode. Models (models/eye_model.h5, models/yawn_model.h5) are not loaded.")
            if HAS_TENSORFLOW:
                messagebox.showwarning(
                    "Models Not Found",
                    "Keras CNN models (.h5) are missing. Run training scripts or place pre-trained models in models/ and restart the app. Falling back to Geometric Mode."
                )
            self.use_cnn_mode.set(False)
        else:
            mode_str = "CNN Classifier Mode" if self.use_cnn_mode.get() else "Geometric Threshold Mode"
            self.log_event(f"Switched monitoring engine to: {mode_str}")

    def test_alarm_sound(self):
        """Triggers a 1-second siren check."""
        self.log_event("Triggering Alarm System check...")
        self.alarm_system.start_siren()
        
        def stop_test():
            time.sleep(1.2)
            self.alarm_system.stop_siren()
            self.log_event("Alarm System check finished.")
            
        threading.Thread(target=stop_test, daemon=True).start()
        self.alarm_system.trigger_voice_alert("Siren test initiated.")

    def calibrate_driver(self):
        """Simulates visual calibration by recording standard EAR/MAR on driver's face mesh."""
        if not self.camera_running:
            messagebox.showwarning("Camera Inactive", "Camera must be started to run calibration.")
            return
            
        self.log_event("Beginning driver profile calibration... Please look straight at the camera.", "CALIBRATE")
        
        # We will trigger a flag in the video processing thread to log/evaluate calibration
        # This will gather the average EAR of the driver over 60 frames and set the threshold 25% lower.
        self.calibration_active = True
        self.calibration_frames = []
        self.calibration_mar_frames = []
        
    def start_camera(self):
        """Starts video capture stream and face mesh processing thread."""
        if self.camera_running:
            return
            
        self.camera_running = True
        self.start_btn.configure(state=tk.DISABLED, bg="#334155")
        self.stop_btn.configure(state=tk.NORMAL, bg="#F43F5E")
        
        # Clean queue
        while not self.result_queue.empty():
            try:
                self.result_queue.get_nowait()
            except queue.Empty:
                break
                
        self.calibration_active = False
        # If auto-calibrate is enabled, begin calibration profiling immediately
        if self.auto_calibrate_on_start.get():
            self.log_event("Auto-calibration enabled on start. Gathering baseline...", "CALIBRATE")
            self.calibration_active = True
            self.calibration_frames = []
            self.calibration_mar_frames = []
        # Launch background video reading thread
        self.video_thread = threading.Thread(target=self.process_video_stream, daemon=True)
        self.video_thread.start()
        self.log_event("Camera capture thread launched.")
        # Start session analytics tracking
        self.session_start_time = time.time()
        self.session_ear_sum = 0.0
        self.session_mar_sum = 0.0
        self.session_sample_count = 0

    def stop_camera(self):
        """Stops video capture stream and cleans alerts."""
        if not self.camera_running:
            return
            
        self.camera_running = False
        if self.widget_exists(self.start_btn):
            self.start_btn.configure(state=tk.NORMAL, bg="#10B981")
        if self.widget_exists(self.stop_btn):
            self.stop_btn.configure(state=tk.DISABLED, bg="#334155")
        
        if self.video_thread is not None:
            self.video_thread.join(timeout=1.5)
            
        # Clean up alarms
        self.alarm_system.stop_all()
        if self.widget_exists(self.video_container):
            try:
                self.draw_placeholder()
            except tk.TclError:
                pass
        if self.widget_exists(self.status_card):
            try:
                self.set_status_ui("System Ready", "#38BDF8", "#1E293B")
            except tk.TclError:
                pass
        self.log_event("Camera capture thread terminated.")

    def process_video_stream(self):
        """Main processing loop executed on a background thread using MediaPipe Tasks FaceLandmarker."""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            self.result_queue.put((None, {"error": "Could not open webcam. Please check your camera connection."}))
            self.camera_running = False
            return

        # Setup MediaPipe Face Landmarker using the modern Tasks API
        face_landmarker = None
        if HAS_MEDIAPIPE and self.face_landmarker_path and os.path.exists(self.face_landmarker_path):
            try:
                base_options = python.BaseOptions(model_asset_path=self.face_landmarker_path)
                options = vision.FaceLandmarkerOptions(
                    base_options=base_options,
                    output_face_blendshapes=False,
                    output_facial_transformation_matrixes=False,
                    num_faces=1,
                    min_face_detection_confidence=0.5,
                    min_face_presence_confidence=0.5,
                    min_tracking_confidence=0.5
                )
                face_landmarker = vision.FaceLandmarker.create_from_options(options)
            except Exception as e:
                print(f"[MediaPipe] FaceLandmarker init error: {e}")

        prev_time = time.time()
        
        while self.camera_running:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.03)
                continue

            # Mirror frame and convert to RGB
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            
            # FPS Calculation
            curr_time = time.time()
            fps_val = 1.0 / (curr_time - prev_time) if curr_time != prev_time else 30.0
            prev_time = curr_time
            
            stats = {
                "face_detected": False,
                "ear": 0.0,
                "mar": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
                "roll": 0.0,
                "head_pose_str": "Forward",
                "fps": fps_val,
                "eye_state": "Open",
                "yawn_state": "No Yawn",
                "is_eyes_closed": False,
                "is_yawning": False,
            }

            if face_landmarker is not None:
                try:
                    # Convert BGR frame to RGB for MediaPipe
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    # Create a MediaPipe Image from the numpy array
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                    # Run inference
                    detection_result = face_landmarker.detect(mp_image)
                    
                    if detection_result.face_landmarks:
                        stats["face_detected"] = True
                        # face_landmarks is a list of lists; get first face
                        landmarks = detection_result.face_landmarks[0]
                        
                        # Extract feature landmark points
                        eye_r_pts = get_landmark_points(landmarks, RIGHT_EYE_INDICES, frame.shape)
                        eye_l_pts = get_landmark_points(landmarks, LEFT_EYE_INDICES, frame.shape)
                        lip_pts = get_landmark_points(landmarks, INNER_LIP_INDICES, frame.shape)
                        
                        # Compute Geometric EAR and MAR (strip Z for 2D calculations)
                        ear_r = calculate_ear(eye_r_pts[:, :2])
                        ear_l = calculate_ear(eye_l_pts[:, :2])
                        ear_val = (ear_r + ear_l) / 2.0
                        mar_val = calculate_mar(lip_pts[:, :2])
                        
                        stats["ear"] = ear_val
                        stats["mar"] = mar_val
                        
                        # Estimate Head Pose angles via SolvePnP
                        pitch, yaw, roll = estimate_head_pose(landmarks, frame.shape)
                        stats["pitch"] = pitch
                        stats["yaw"] = yaw
                        stats["roll"] = roll
                        
                        # Classify head pose text
                        head_pose_status = "Forward"
                        if pitch > self.head_pose_pitch_threshold:
                            head_pose_status = "Looking Down"
                        elif yaw > self.head_pose_yaw_threshold:
                            head_pose_status = "Looking Left"
                        elif yaw < -self.head_pose_yaw_threshold:
                            head_pose_status = "Looking Right"
                        stats["head_pose_str"] = head_pose_status
                        
                        # ---- INFERENCE / CLASSIFICATION DECISIONS ----
                        is_eyes_closed = False
                        is_yawning = False
                        
                        if self.use_cnn_mode.get() and self.models_loaded:
                            # CNN eye classifier inference
                            crop_eye_r = crop_region(frame, eye_r_pts, padding=12)
                            crop_eye_l = crop_region(frame, eye_l_pts, padding=12)
                            
                            cnn_eyes_closed_count = 0
                            if crop_eye_r is not None and crop_eye_r.size > 0:
                                crop_eye_r = cv2.resize(crop_eye_r, (64, 64))
                                crop_eye_r = np.expand_dims(crop_eye_r.astype(np.float32) / 255.0, axis=0)
                                pred_r = self.eye_model.predict(crop_eye_r, verbose=0)[0][0]
                                if pred_r < 0.5:
                                    cnn_eyes_closed_count += 1
                                    
                            if crop_eye_l is not None and crop_eye_l.size > 0:
                                crop_eye_l = cv2.resize(crop_eye_l, (64, 64))
                                crop_eye_l = np.expand_dims(crop_eye_l.astype(np.float32) / 255.0, axis=0)
                                pred_l = self.eye_model.predict(crop_eye_l, verbose=0)[0][0]
                                if pred_l < 0.5:
                                    cnn_eyes_closed_count += 1
                                    
                            is_eyes_closed = (cnn_eyes_closed_count >= 1)
                            stats["eye_state"] = "Closed" if is_eyes_closed else "Open"
                            
                            # CNN yawn classifier inference
                            crop_mouth = crop_region(frame, lip_pts, padding=16)
                            if crop_mouth is not None and crop_mouth.size > 0:
                                crop_mouth = cv2.resize(crop_mouth, (64, 64))
                                crop_mouth = np.expand_dims(crop_mouth.astype(np.float32) / 255.0, axis=0)
                                pred_yawn = self.yawn_model.predict(crop_mouth, verbose=0)[0][0]
                                is_yawning = pred_yawn > 0.5
                                stats["yawn_state"] = "Yawning" if is_yawning else "No Yawn"
                        else:
                            # Geometric threshold classification
                            is_eyes_closed = ear_val < self.ear_threshold.get()
                            is_yawning = mar_val > self.mar_threshold.get()
                            stats["eye_state"] = "Closed" if is_eyes_closed else "Open"
                            stats["yawn_state"] = "Yawning" if is_yawning else "No Yawn"
                        
                        stats["is_eyes_closed"] = is_eyes_closed
                        stats["is_yawning"] = is_yawning
                        
                        # ---- LANDMARK VISUAL OVERLAYS ----
                        for pt in eye_r_pts:
                            cv2.circle(frame, (int(pt[0]), int(pt[1])), 2, (255, 255, 0), -1)
                        for pt in eye_l_pts:
                            cv2.circle(frame, (int(pt[0]), int(pt[1])), 2, (255, 255, 0), -1)
                        for pt in lip_pts:
                            cv2.circle(frame, (int(pt[0]), int(pt[1])), 2, (0, 165, 255), -1)
                            
                        if is_eyes_closed:
                            cv2.putText(frame, "EYES CLOSED", (20, 50), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 0, 255), 2)
                        if is_yawning:
                            cv2.putText(frame, "YAWNING DETECTED", (20, 80), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 140, 255), 2)
                        if head_pose_status != "Forward":
                            cv2.putText(frame, f"POSE: {head_pose_status.upper()}", (20, 110), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 255), 2)
                            
                        # Draw head direction vector using projection from solvePnP
                        try:
                            projected = project_head_direction(landmarks, frame.shape, arrow_length=90.0)
                            if projected is not None:
                                (nose_xy, proj_xy) = projected
                                cv2.line(frame, nose_xy, proj_xy, (0, 255, 0), 2)
                                cv2.circle(frame, proj_xy, 4, (0, 0, 255), -1)
                        except Exception:
                            pass


                except Exception as e:
                    print(f"[FaceLandmarker] Frame processing error: {e}")
                    
            # Place processed frame + stats into the queue for the GUI thread
            rgb_result = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            try:
                self.result_queue.put((rgb_result, stats), block=False)
            except queue.Full:
                try:
                    self.result_queue.get_nowait()
                    self.result_queue.put((rgb_result, stats), block=False)
                except Exception:
                    pass
                    
        cap.release()
        if face_landmarker is not None:
            face_landmarker.close()



    def gui_update_loop(self):
        """Polls queue updates from background video processing thread and refreshes dashboard widgets."""
        if self.shutting_down or not self.widget_exists(self.root):
            return

        try:
            while True:
                rgb_frame, stats = self.result_queue.get_nowait()
                
                # Check for camera capturing errors
                if rgb_frame is None:
                    self.stop_camera()
                    if self.widget_exists(self.root):
                        messagebox.showerror("Camera Error", stats.get("error", "Unknown camera error."))
                    return

                # Update frames display on main canvas
                self.display_frame_on_canvas(rgb_frame)
                
                # Update telemetries if face is found (pass frame for snapshot/adaptive logic)
                if stats.get("face_detected", False):
                    self.process_telemetry(stats, rgb_frame)
                    # Update session analytics accumulators
                    try:
                        self.session_ear_sum += stats.get("ear", 0.0)
                        self.session_mar_sum += stats.get("mar", 0.0)
                        self.session_sample_count += 1
                        # Update analytics UI
                        if self.session_start_time:
                            elapsed = int(time.time() - self.session_start_time)
                            self.analytics_runtime_label.configure(text=f"Runtime: {elapsed}s")
                        if self.session_sample_count > 0:
                            avg_ear = self.session_ear_sum / self.session_sample_count
                            avg_mar = self.session_mar_sum / self.session_sample_count
                            self.analytics_avg_ear_label.configure(text=f"Avg EAR: {avg_ear:.2f}")
                            self.analytics_avg_mar_label.configure(text=f"Avg MAR: {avg_mar:.2f}")
                            self.analytics_counts_label.configure(text=f"Blinks: {self.blink_count}  Yawns: {self.yawn_count}")
                    except Exception:
                        pass
                else:
                    self.set_status_ui("NO FACE DETECTED", "#F43F5E", "#1E293B")
                    self.fps = stats.get("fps", 0.0)
                    self.blink_card.configure(text=str(self.blink_count))
                    self.yawn_card.configure(text=str(self.yawn_count))
                    self.head_pose_card.configure(text="N/A")
                    
        except queue.Empty:
            pass
        except tk.TclError:
            return
            
        # Schedule next update
        try:
            if self.widget_exists(self.root):
                self.root.after(15, self.gui_update_loop)
        except tk.TclError:
            return

    def display_frame_on_canvas(self, rgb_image):
        """Renders raw RGB NumPy image scaled fit to the Tkinter canvas."""
        if not self.widget_exists(self.video_container):
            return

        try:
            w = self.video_container.winfo_width()
            h = self.video_container.winfo_height()
        except tk.TclError:
            return
        
        if w < 10 or h < 10:
            return
            
        # Convert array to PIL Image
        img = Image.fromarray(rgb_image)
        
        # Fit image sizing inside canvas, preserving ratio
        img.thumbnail((w, h), Image.Resampling.LANCZOS)
        
        # Create PhotoImage container
        self.current_imgtk = ImageTk.PhotoImage(image=img)
        
        # Display image
        self.video_container.delete("all")
        self.video_container.create_image(w // 2, h // 2, anchor=tk.CENTER, image=self.current_imgtk)

    def process_telemetry(self, stats, rgb_frame=None):
        """Processes numerical results, tracks timing events, controls sirens/alerts and updates widgets."""
        ear = stats["ear"]
        mar = stats["mar"]
        pitch = stats["pitch"]
        yaw = stats["yaw"]
        roll = stats["roll"]
        head_pose = stats["head_pose_str"]
        self.fps = stats["fps"]
        
        # 1. Update text telemetry numbers
        self.ear_val_label.configure(text=f"{ear:.2f}")
        self.mar_val_label.configure(text=f"{mar:.2f}")
        self.fps_label = self.fps  # storage reference
        
        # 2. Update horizontal widgets bars
        self.update_horizontal_bar(self.ear_canvas, ear, 0.40, "#10B981" if ear >= self.ear_threshold.get() else "#F43F5E")
        self.update_horizontal_bar(self.mar_canvas, mar, 0.75, "#38BDF8" if mar <= self.mar_threshold.get() else "#F59E0B")
        
        # 3. Update counter cards texts
        self.yawn_card.configure(text=str(self.yawn_count))
        self.head_pose_card.configure(text=head_pose)
        
        # Update head pose card text color based on orientation
        if head_pose == "Forward":
            self.head_pose_card.configure(fg="#10B981")
        else:
            self.head_pose_card.configure(fg="#F59E0B")

        # 4. Calibration Engine Profile Gathering
        if getattr(self, "calibration_active", False):
            self.calibration_frames.append(ear)
            self.calibration_mar_frames.append(mar)
            cal_len = len(self.calibration_frames)
            
            self.set_status_ui(f"CALIBRATING ({int(cal_len/60*100)}%)", "#F59E0B", "#1E293B")
            
            if cal_len >= 60:
                self.calibration_active = False
                avg_ear = np.mean(self.calibration_frames)
                avg_mar = np.mean(self.calibration_mar_frames)
                
                # Recalculate parameters (sleep threshold set at 75% of average resting EAR)
                calibrated_ear = float(avg_ear * 0.72)
                # Yawn threshold set at 150% of average resting MAR
                calibrated_mar = float(avg_mar * 1.55)
                
                self.ear_threshold.set(round(calibrated_ear, 2))
                self.mar_threshold.set(round(calibrated_mar, 2))
                self.update_sliders_values()
                
                self.log_event(f"Calibration successful! Avg EAR: {avg_ear:.3f} -> Threshold: {calibrated_ear:.2f}", "CALIBRATE")
                self.log_event(f"Avg MAR: {avg_mar:.3f} -> Threshold: {calibrated_mar:.2f}", "CALIBRATE")
                self.set_status_ui("Calibration Complete", "#10B981", "#1E293B")
            return
        # Append EAR to rolling history used by adaptive thresholding
        try:
            if self.adaptive_threshold_enabled.get():
                self.ear_history.append(ear)
                if len(self.ear_history) >= 30:
                    # Compute short moving average and gently nudge threshold towards expected resting value
                    moving_avg = float(np.mean(self.ear_history))
                    target_thresh = max(0.10, moving_avg * 0.74)
                    current = float(self.ear_threshold.get())
                    # Smooth adjustment: small step toward target
                    new_thresh = round(current * 0.98 + target_thresh * 0.02, 3)
                    self.ear_threshold.set(new_thresh)
                    self.update_sliders_values()
        except Exception:
            pass

        # ----------------- DROWSINESS STATE CLASSIFICATION MACHINE -----------------
        is_sleeping = False
        is_yawning = stats["is_yawning"]
        is_distracted = head_pose != "Forward"
        
        current_time = time.time()
        
        # A. Sleep Check (Eyelids tracking)
        ear_closed_now = bool(stats["is_eyes_closed"])

        # Blink stability tuning: small hysteresis + cooldown
        # Closed duration must be within [min_blink, max_blink] to count.
        min_blink = 0.05
        max_blink = 0.9
        blink_cooldown = 0.25

        if ear_closed_now:
            if self.eyes_closed_start is None:
                self.eyes_closed_start = current_time
            else:
                elapsed_sleep = current_time - self.eyes_closed_start
                # If closed for more than 5 seconds -> SLEEP ALERT
                if elapsed_sleep >= 5.0:
                    is_sleeping = True
                    # Fatigue score climbs very fast
                    self.fatigue_score = min(100.0, self.fatigue_score + 0.35)
        else:
            # Handle eyes open transition -> potential blink registered
            if self.eyes_closed_start is not None:
                closed_duration = current_time - self.eyes_closed_start
                if min_blink <= closed_duration <= max_blink:
                    # Enforce blink cooldown to prevent double-count on noisy EAR
                    if current_time - getattr(self, "last_blink_time", 0.0) >= blink_cooldown:
                        self.last_blink_time = current_time
                        self.blink_count += 1
                        self.blink_card.configure(text=str(self.blink_count))
                self.eyes_closed_start = None

        # B. Yawn Check
        if is_yawning:
            if self.yawn_start is None:
                self.yawn_start = current_time
            else:
                elapsed_yawn = current_time - self.yawn_start
                # Keep track of yawns. Must be continuous yawn for 1.2s and cooldown check
                if elapsed_yawn >= 1.2 and (current_time - self.last_yawn_event_time > 8.0):
                    self.yawn_count += 1
                    self.last_yawn_event_time = current_time
                    self.yawn_event_active = True
                    self.fatigue_score = min(100.0, self.fatigue_score + 15.0)  # Heavy fatigue penalty
                    self.log_event("YAWNING DETECTED! Fatigue level incremented (+15%)", "WARNING", True, ear, mar)
        else:
            self.yawn_start = None
            self.yawn_event_active = False

        # C. Distraction check
        if is_distracted:
            if self.distracted_start is None:
                self.distracted_start = current_time
            else:
                elapsed_distracted = current_time - self.distracted_start
                if elapsed_distracted >= 1.5:
                    self.fatigue_score = min(100.0, self.fatigue_score + 0.08)
        else:
            self.distracted_start = None
            self.distracted_event_active = False

        # Fatigue Decay: slowly recover if driver is alert
        if not is_sleeping and not is_yawning and not is_distracted:
            self.fatigue_score = max(0.0, self.fatigue_score - 0.015)

        # ----------------- UI STATUS & ALARM CONTROLS -----------------
        # Use event-based transitions so sirens/voice/logging happen once per episode.
        if is_sleeping:
            self.set_status_ui("SLEEP WARNING!", "#FFFFFF", "#F43F5E")

            if not self.sleep_event_active:
                self.sleep_event_active = True
                self.sleep_event_start_time = current_time
                # Start siren + immediate voice once
                if self.sound_enabled.get():
                    self.alarm_system.start_siren()
                    self.alarm_system.trigger_voice_alert("Wake Up! Driver is Sleeping!")
                self.log_event("CRITICAL: DRIVER IS SLEEPING! Siren activated.", "CRITICAL", True, ear, mar)
                # Save a snapshot image for evidence and offline analysis
                try:
                    snaps_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snapshots")
                    os.makedirs(snaps_dir, exist_ok=True)
                    if rgb_frame is not None:
                        bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
                        fname = os.path.join(snaps_dir, f"sleep_event_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
                        cv2.imwrite(fname, bgr)
                        self.log_event(f"Snapshot saved: {fname}", "INFO")
                except Exception as e:
                    self.log_event(f"Failed to save snapshot: {e}", "ERROR")

            # Log/sms only after stable duration windows
            if self.sms_simulation_enabled.get() and self.sleep_event_start_time is not None:
                sleep_duration = current_time - self.sleep_event_start_time
                if 4.0 <= sleep_duration < 4.2:
                    self.log_event("SMS ALERT SENT: 'Alert! Driver asleep at GPS: 12.9716, 77.5946'", "SMS")

        else:
            # Sleep episode ended
            if self.sleep_event_active:
                self.sleep_event_active = False
                self.sleep_event_start_time = None

        if (not is_sleeping) and is_yawning:
            self.set_status_ui("YAWNING", "#0F172A", "#F59E0B")
            self.alarm_system.stop_siren()
        elif (not is_sleeping) and is_distracted:
            self.set_status_ui(head_pose.upper(), "#0F172A", "#F59E0B")
            self.alarm_system.stop_siren()

            # Distracted voice once per episode with cooldown
            if self.distracted_start is not None and (current_time - self.distracted_start) >= 2.0:
                if current_time - self.last_distracted_voice_time >= 6.0:
                    self.last_distracted_voice_time = current_time
                    if self.sound_enabled.get():
                        self.alarm_system.trigger_voice_alert("Please focus on the road.")
                    self.log_event("WARNING: Driver distracted / looking away.", "WARNING", True, ear, mar)
        elif (not is_sleeping) and (not is_yawning) and (not is_distracted):
            # Check fatigue scoring alerts
            if self.fatigue_score > 80.0:
                self.set_status_ui("SEVERE FATIGUE", "#FFFFFF", "#F59E0B")
                if self.sound_enabled.get() and (current_time - getattr(self, "last_fatigue_voice_time", 0.0) > 12.0):
                    self.last_fatigue_voice_time = current_time
                    self.alarm_system.trigger_voice_alert("High fatigue level. Recommend pulling over.")
            elif self.fatigue_score > 40.0:
                self.set_status_ui("DROWSY DRIVER", "#0F172A", "#F59E0B")
            else:
                self.set_status_ui("DRIVER AWAKE", "#10B981", "#1E293B")

            self.alarm_system.stop_siren()

        # Update Fatigue Score Widgets
        self.draw_radial_gauge(self.fatigue_score)

        # Fatigue description labeling
        if self.fatigue_score < 30.0:
            self.fatigue_desc_label.configure(text="STATUS: EXCELLENT", fg="#10B981")
        elif self.fatigue_score < 60.0:
            self.fatigue_desc_label.configure(text="STATUS: CAUTION", fg="#F59E0B")
        else:
            self.fatigue_desc_label.configure(text="STATUS: DANGER", fg="#F43F5E")

    def export_session_report(self):
        """Exports a small CSV summary report for the current session."""
        try:
            if self.session_sample_count == 0:
                messagebox.showinfo("No Data", "No session data to export.")
                return
            base_dir = os.path.dirname(os.path.abspath(__file__))
            reports_dir = os.path.join(base_dir, "reports")
            os.makedirs(reports_dir, exist_ok=True)
            fname = os.path.join(reports_dir, f"session_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
            with open(fname, mode="w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["SessionStart", datetime.fromtimestamp(self.session_start_time).strftime('%Y-%m-%d %H:%M:%S')])
                writer.writerow(["DurationSeconds", int(time.time() - self.session_start_time)])
                writer.writerow(["Samples", self.session_sample_count])
                writer.writerow(["AvgEAR", f"{(self.session_ear_sum / self.session_sample_count):.3f}"])
                writer.writerow(["AvgMAR", f"{(self.session_mar_sum / self.session_sample_count):.3f}"])
                writer.writerow(["BlinkCount", self.blink_count])
                writer.writerow(["YawnCount", self.yawn_count])
            messagebox.showinfo("Report Exported", f"Session report saved: {fname}")
            self.log_event(f"Session report exported: {fname}")
        except Exception as e:
            messagebox.showerror("Export Failed", str(e))

    def open_snapshots_folder(self):
        """Opens the snapshots folder in Windows Explorer."""
        snaps_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snapshots")
        os.makedirs(snaps_dir, exist_ok=True)
        try:
            if sys.platform.startswith("win"):
                subprocess.Popen(["explorer", snaps_dir])
            else:
                subprocess.Popen(["xdg-open", snaps_dir])
        except Exception as e:
            messagebox.showerror("Open Folder Failed", str(e))



def main():
    if tk is None or ttk is None or messagebox is None:
        raise RuntimeError("Tkinter is required to run the desktop GUI locally.")

    root = tk.Tk()
    
    # Configure custom styling theme
    style = ttk.Style()
    style.configure("TScale", background="#1E293B", troughcolor="#334155")
    
    app = DrowsinessDetectorApp(root)
    
    # Handle protocol window closing cleanly
    def on_closing():
        app.shutting_down = True
        app.stop_camera()
        try:
            root.destroy()
        except tk.TclError:
            pass
        
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()


def app(environ, start_response):
    status = f"{HTTPStatus.OK.value} {HTTPStatus.OK.phrase}"
    body = b"Driver drowsiness detector entrypoint is active. Use the desktop app locally with python main.py."
    headers = [("Content-Type", "text/plain; charset=utf-8")]
    start_response(status, headers)
    return [body]


application = app


if __name__ == "__main__":
    main()
