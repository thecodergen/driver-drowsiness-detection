# AI-Powered Driver Drowsiness Detection System

This is a real-time computer vision system that monitors driver alertness by tracking facial landmarks, eye aspect ratios, mouth movements, and head orientation. It alerts the driver with audible sirens, voice announcements, and simulated SMS logs when signs of drowsiness or distraction are detected.

---

## Key Features

1. **Dual-Classifier Architecture**:
   - **Geometric Mode (High Reliability Fallback)**: Computes Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR) mathematically from landmarks. Runs efficiently without deep learning runtimes.
   - **CNN Classifier Mode**: Employs deep learning convolutional neural networks (`eye_model.h5` and `yawn_model.h5`) to analyze real-time crops of the driver's eyes and mouth.
2. **Head Pose Tracking**:
   - Computes 3D head rotation angles (pitch, yaw, roll) from face mesh projections.
   - Triggers voice announcements if the driver looks away from the road (distracted state) or looks down for more than 1.5 seconds.
3. **Smart Alarm System**:
   - Sweeping siren frequency alarm loops instantly when sleep is detected.
   - Text-to-Speech (TTS) alerts say: *"Wake Up! Driver is Sleeping!"* or *"Please focus on the road!"* based on the context.
   - Automatic hardware-safe fallback to Windows built-in `winsound` audio API if external sound packages are missing.
4. **Real-time Premium Dashboard**:
   - Modern dark-mode Slate/Indigo visual layout.
   - Real-time webcam canvas feed highlighting facial mesh nodes and 3D direction vectors.
   - Live telemetry progress bars for EAR/MAR and circular gauge representing cumulative Fatigue Level (0-100%).
   - Counters tracking blink count, yawn count, and current head posture.
   - Live sliding sliders to adjust EAR sleep thresholds and MAR yawn thresholds.
   - Profiling calibration button that computes custom driver facial baselines over 60 frames.
5. **CSV Event Logger**:
   - Logs fatigue scoring, event types (Sleep alerts, yawns, look-away distractions), and timestamps to `trip_history.csv` for trip history analytics.

---

## Folder Structure

```
Driver-Drowsiness-Detection/
│
├── dataset/
│   ├── open_eye/          # Generated synthetic training open eye crops
│   ├── closed_eye/        # Generated synthetic training closed eye crops
│   ├── yawn/              # Generated synthetic training yawning mouth crops
│   └── no_yawn/           # Generated synthetic training normal mouth crops
│
├── models/
│   ├── eye_model.h5       # Trained CNN Eye Classifier Keras Model
│   └── yawn_model.h5      # Trained CNN Yawn Classifier Keras Model
│
├── alarm/
│   └── alarm.wav          # Generated synthetic sweep siren WAV audio
│
├── utils/
│   ├── ear.py             # Geometric Eye Aspect Ratio logic
│   ├── mar.py             # Geometric Mouth Aspect Ratio logic
│   ├── face_utils.py      # Facial mapping, crops, and SolvePnP Head Pose
│   └── alarm.py           # Background thread audio loop and TTS triggers
│
├── training/
│   ├── train_eye.py       # CNN Eye State Model training script
│   └── train_yawn.py      # CNN Yawn State Model training script
│
├── main.py                # Dashboard application entry point
├── requirements.txt       # Python packages dependencies
└── README.md              # System documentation (This file)
```

---

## Installation & Setup

1. **Clone or copy** this repository to your local directory.
2. **Create a Python 3.11 virtual environment** and activate it:
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   Or, for Command Prompt:
   ```cmd
   py -3.11 -m venv .venv
   .\.venv\Scripts\activate.bat
   ```
3. **Install** required packages inside the activated venv:
   ```bash
   pip install -r requirements.txt
   ```

> Note: This project has been verified with Python 3.11. A working environment is stored in `.venv`. If an older broken environment existed, it may have been renamed to `.venv_old` during repair.

---

## Model Training

If you do not have pre-downloaded images, the training scripts contain custom drawing routines that generate synthetic datasets representing open/closed eyes and yawning/normal mouth states automatically.

1. **Train Eye CNN Classifier**:
   ```bash
   python training/train_eye.py
   ```
   This will train the CNN on synthetic eye shape images and save the model to `models/eye_model.h5`.

2. **Train Yawn CNN Classifier**:
   ```bash
   python training/train_yawn.py
   ```
   This will train the CNN on synthetic mouth shape images and save the model to `models/yawn_model.h5`.

---

## Running the Application

Launch the real-time monitoring dashboard by running:
```bash
python main.py
```

### Dashboard Usage
1. Click **START CAMERA** to initiate the webcam monitoring thread.
2. Adjust the sliders to configure your sleep EAR threshold or click **CALIBRATE FACE** (and look straight ahead) to let the system measure your baseline resting parameters automatically.
3. Toggle the **Use CNN Classifier** checkbox to switch between geometric thresholding and CNN inference mode.
4. View system events, fatigue scoring trends, and SMS simulation warnings live in the bottom console text box and the generated `trip_history.csv` file.

---

## GitHub & Deployment

### Prepare the repository
1. Initialize git in the repository if needed:
   ```powershell
   git init
   git add .
   git commit -m "Initial add: driver drowsiness detection"
   ```
2. Create a GitHub repository and connect it:
   ```powershell
   git remote add origin https://github.com/<your-user>/<repo-name>.git
   git branch -M main
   git push -u origin main
   ```

### GitHub workflow
This repository includes a GitHub Actions workflow at `.github/workflows/python-app.yml` to:
- install Python 3.11
- install `requirements.txt`
- verify that `models/eye_model.h5` and `models/yawn_model.h5` exist
- run a basic smoke test

### Deploy locally with `deploy.bat`
Use `deploy.bat` to create and prepare a fresh local environment:
```powershell
.\deploy.bat
```
To run the app after deployment:
```powershell
.\deploy.bat run
```

### Create a release package with `package.bat`
Use `package.bat` to build a ZIP archive of the project for distribution:
```powershell
.\package.bat
```
The release archive will be created under the `dist\` folder.

For a full release process, see `RELEASE.md`.

### Publish a GitHub release
After packaging the ZIP, publish it to GitHub Releases manually or with GitHub CLI.

Manual steps:
1. Go to your repository on GitHub.
2. Click **Releases** > **Draft a new release**.
3. Choose a tag name like `v1.0.0`.
4. Upload the generated ZIP from `dist\`.
5. Publish the release.

Optional GitHub CLI:
```powershell
gh release create v1.0.0 dist\driver-drowsiness-*.zip --title "Driver Drowsiness 1.0" --notes "Windows deployment package"
```

### Important files
- `.gitignore` — excludes `.venv`, old envs, model binaries, and logs
- `deploy.bat` — local deployment helper for Windows
- `package.bat` — creates a ZIP release archive of the repository
- `RELEASE.md` — release checklist and publishing steps
- `CHANGELOG.md` — version history and release notes
- `.github/workflows/python-app.yml` — CI workflow for GitHub Actions
- `requirements.txt` — Python dependency list
- `models/eye_model.h5` and `models/yawn_model.h5` — required ML models

### Notes
- Prefer source deployment on Windows because TensorFlow and MediaPipe are easier to manage in a Python 3.11 venv.
- The project is not currently packaged as a standalone installer. Use `deploy.bat` or manual venv setup for the most reliable deployment.
