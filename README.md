# Real-Time Face & Hand Tracking with MediaPipe & IP Webcam

A Python-based computer vision project that performs real-time face detection and 21-point hand landmark tracking. Instead of a standard webcam, this project uses your mobile phone as a wireless camera stream using the **IP Webcam** app.

---

## 🚀 Features

- **Real-Time Face Detection (`face_detector.py`)**: Uses the MediaPipe Face Detector task to locate faces in a video stream, drawing bounding boxes and displaying detection confidence scores.
- **Hand Landmark Tracking (`hand_tracker.py`)**: Tracks up to 2 hands simultaneously, plotting 21 landmarks (wrist, joints, fingertips) and identifying handedness (Left/Right) in real-time.
- **Mobile Camera Stream Integration**: Connects over Wi-Fi to a phone camera stream, removing the need for a USB webcam.

---

## 🛠️ Prerequisites & Installation

Follow these steps to set up the environment and dependencies:

### 1. Clone and Open the Project
Ensure you are in the project root directory:
```bash
cd tracking
```

### 2. Set Up a Virtual Environment (Recommended)
Creating a virtual environment keeps your global Python packages clean:
```bash
# Create the virtual environment
python -m venv .venv

# Activate it (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Activate it (Windows Command Prompt)
.venv\Scripts\activate.bat

# Activate it (macOS/Linux)
source .venv/bin/activate
```

### 3. Install Dependencies
Install the required external libraries using `pip`:
```bash
pip install opencv-python mediapipe
```

---

## 📱 Setting Up Your Phone as a Camera (IP Webcam)

This project connects to a video stream over your local network. Follow these steps to prepare your phone:

1. **Install IP Webcam**: Download the **IP Webcam** app from the Google Play Store (or an equivalent IP camera application on iOS).
2. **Connect to Wi-Fi**: Ensure both your computer and your phone are connected to the **same local Wi-Fi network**.
3. **Start the Server**: Open the IP Webcam app, scroll to the bottom, and tap **Start server**.
4. **Get the URL**: 
   - A video feed will start on your phone, displaying an IP address at the bottom of the screen (e.g., `http://192.168.0.107:8080`).
   - The streaming URL for video capture is typically the IP address followed by `/video`. For example: `http://192.168.0.107:8080/video`.

---

## ⚙️ Configuration

Before running the scripts, you must update the streaming URL in the code to match your phone's IP address.

1. Open [face_detector.py](face_detector.py) or [hand_tracker.py](hand_tracker.py).
2. Find the line defining the stream URL:
   ```python
   # In face_detector.py:
   stream_url = "http://192.168.0.107:8080/video"

   # In hand_tracker.py: (same)
   STREAM_URL = "http://192.168.0.107:8080/video"
   ```
3. Replace the IP address with the one shown in your IP Webcam app, then save the file.

---

## 🏃‍♂️ How to Run

Make sure your virtual environment is active and your IP Webcam server is running on your phone.

### Face Detector
Runs real-time face detection using the `face_detector.tflite` model:
```bash
python face_detector.py
```

### Hand Tracker
Tracks hand joints, draws connection lines, and labels left/right hand using the `hand_landmarker.task` model:
```bash
python hand_tracker.py
```

> **Tip:** With the window selected, press **`q`** on your keyboard to stop the stream and close the program.

---

## 📁 Repository Structure

```
tracking/
├── .venv/                   # Virtual environment folder (ignored by git)
├── face_detector.tflite     # MediaPipe Face Detection model asset
├── hand_landmarker.task     # MediaPipe Hand Landmarker model asset
├── face_detector.py         # Main script for Face Detection
├── hand_tracker.py          # Main script for Hand Landmark Tracking
├── README.md                # Project documentation
└── .gitignore               # Git ignore file (rules for ignoring venv/IDE files)
```

---

## 🔍 Under the Hood: MediaPipe Tasks API

Unlike the legacy MediaPipe APIs, this project uses the new **MediaPipe Tasks API** which offers a unified and streamlined experience across different platforms.

- **Running Mode (`VIDEO`)**: Configured specifically for video files or camera streams where timestamps are provided (`detect_for_video` / `detect_for_video`). This ensures temporal consistency and smoother tracking compared to processing standalone images.
- **Model Bundles**: 
  - `face_detector.tflite` is a lightweight model specialized in finding bounding boxes for human faces.
  - `hand_landmarker.task` is a multi-stage model that first localizes hands and then detects 21 landmark locations within the hand region.
