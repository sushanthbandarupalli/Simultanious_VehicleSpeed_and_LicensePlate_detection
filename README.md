# 🚗 AI-Powered Vehicle Speed Estimation & Automatic License Plate Recognition System

> A real-time intelligent traffic monitoring system that combines **YOLO Object Detection**, **DeepSORT Tracking**, **Speed Estimation**, **Automatic Number Plate Recognition (ANPR)**, and **FastAPI** to detect vehicles, estimate speed, track movement, and extract license plate information from video streams.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![YOLO](https://img.shields.io/badge/YOLO-Object_Detection-green)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-success)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-orange)
![EasyOCR](https://img.shields.io/badge/EasyOCR-OCR-red)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

---

# 📌 Overview

Modern transportation systems require intelligent monitoring solutions to improve road safety, traffic management, and law enforcement.

This project introduces an AI-driven traffic surveillance system capable of:

* 🚘 Detecting vehicles in real-time
* 🎯 Tracking vehicles across video frames
* ⚡ Estimating vehicle speed
* 🔤 Extracting license plate numbers
* 📊 Logging vehicle information
* 🌐 Streaming processed video through a web interface

The system leverages state-of-the-art computer vision techniques and deep learning models to provide automated traffic analysis and monitoring.

---

# 🎯 Problem Statement

Traditional traffic monitoring systems often require expensive hardware and manual supervision.

Key challenges include:

* Vehicle identification
* Speed monitoring
* Traffic violation detection
* License plate recognition
* Real-time data processing

This project addresses these challenges through an automated AI-powered pipeline capable of processing video streams efficiently.

---

# ✨ Key Features

## 🚗 Vehicle Detection

* Real-time vehicle identification
* Multiple vehicle class support
* High-speed inference using YOLO

## 🎯 Vehicle Tracking

* Unique vehicle ID assignment
* Persistent tracking across frames
* Multi-object tracking using DeepSORT

## ⚡ Speed Estimation

* Frame-by-frame position analysis
* Distance-based speed calculation
* Continuous speed monitoring

## 🔤 Automatic Number Plate Recognition (ANPR)

* License plate localization
* OCR-based text extraction
* Vehicle-license plate mapping

## 📊 Data Logging

* Vehicle records
* Speed information
* License plate details
* CSV export functionality

## 🌐 Web-Based Interface

* FastAPI backend
* Browser-based dashboard
* Real-time video streaming

---

# 🏗️ System Architecture

```text
Video Stream
      │
      ▼
YOLO Vehicle Detection
      │
      ▼
DeepSORT Tracking
      │
      ▼
Vehicle ID Assignment
      │
      ▼
Speed Estimation
      │
      ▼
License Plate Detection
      │
      ▼
OCR Text Extraction
      │
      ▼
Data Logging
      │
      ▼
Web Dashboard
```

---

# 🧠 Technologies Used

## Programming Language

* 🐍 Python

## Computer Vision

* OpenCV

## Deep Learning

* YOLOv11
* PyTorch

## Object Tracking

* DeepSORT

## OCR

* EasyOCR

## Backend

* FastAPI

## Streaming

* WebRTC

## Data Handling

* Pandas
* NumPy

---

# 🤖 AI Models Used

## YOLOv11

Used for:

* Vehicle Detection
* License Plate Detection

Model Files:

```text
models/
├── yolo11n.pt
└── ANPR.pt
```

### Benefits

* High detection accuracy
* Real-time performance
* Lightweight inference

---

## DeepSORT

Used for:

* Vehicle Tracking
* Unique Object Identification
* Motion Tracking

### Features

* Robust object association
* Stable tracking across frames
* Multi-object support

---

## EasyOCR

Used for:

* License Plate Text Recognition
* Character Extraction
* Number Plate Digit Identification

### Supported Functions

* OCR preprocessing
* Character recognition
* Text extraction

---

# 📂 Project Structure

```text
Simultanious_VehicleSpeed_and_LicensePlate_detection/
│
├── models/
│   ├── yolo11n.pt
│   └── ANPR.pt
│
├── static/
│   ├── index.html
│   ├── css/
│   └── js/
│
├── outputs/
│
├── app.py
├── main.py
├── speed_estimation.py
├── license_plate_detection.py
├── tracking.py
│
├── requirements.txt
│
└── README.md
```

---

# 🔄 Workflow

## Step 1

Video stream is received from:

* Uploaded video
* Live camera feed

---

## Step 2

YOLO detects vehicles within each frame.

---

## Step 3

DeepSORT assigns a unique tracking ID to every detected vehicle.

Example:

```text
Vehicle #1
Vehicle #2
Vehicle #3
```

---

## Step 4

Vehicle movement is analyzed across frames.

---

## Step 5

Speed estimation module calculates vehicle speed.

---

## Step 6

License plates are detected using a dedicated YOLO model.

---

## Step 7

EasyOCR extracts text from detected plates.

Example:

```text
AP39AB1234
TS08XY5678
```

---

## Step 8

Vehicle information is stored and displayed.

---

# 🚀 Installation

## Clone Repository

```bash
git clone https://github.com/yourusername/vehicle-speed-estimation-and-license-plate-recognition.git
```

```bash
cd vehicle-speed-estimation-and-license-plate-recognition
```

---

## Create Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / Mac

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Application

## Start FastAPI Server

```bash
uvicorn app:app --reload
```

or

```bash
python app.py
```

---

## Open Browser

```text
http://127.0.0.1:8000
```

---

# 📡 API Features

The FastAPI backend provides:

* Video upload endpoint
* Frame processing pipeline
* Real-time inference
* Vehicle data retrieval
* Detection result visualization

---

# 📊 Output Information

The system generates:

| Field         | Description                |
| ------------- | -------------------------- |
| Vehicle ID    | Unique tracking identifier |
| Vehicle Type  | Detected vehicle class     |
| Speed         | Estimated speed            |
| License Plate | OCR extracted plate        |
| Timestamp     | Detection time             |

---

# 🎯 Applications

## 🚦 Smart Traffic Monitoring

Monitor vehicle flow and congestion.

## 🚔 Traffic Law Enforcement

Identify speeding vehicles automatically.

## 🏙️ Smart City Infrastructure

Enable intelligent transportation systems.

## 🅿️ Parking Management

Vehicle identification and entry monitoring.

## 🛡️ Security Surveillance

Track and identify vehicles in secured areas.

---

# 📈 Future Enhancements

* Real-time CCTV integration
* Traffic violation alerts
* Cloud deployment
* Multi-camera tracking
* Vehicle counting analytics
* Dashboard visualization
* Speed limit violation notifications
* Number plate database integration
* AI-powered traffic prediction

---

# ⚠️ Limitations

* OCR accuracy depends on image quality.
* Performance may decrease under poor lighting conditions.
* Motion blur can affect plate recognition.
* Camera calibration affects speed estimation accuracy.

---

# 📷 Demo & Screenshots

<img width="400" height="225" alt="480800209-1a65d987-95c1-40be-b101-e5b58a9d0f2f" src="https://github.com/user-attachments/assets/a9b30924-1b7f-4822-a46d-8a6db4b7e034" />


---

# 👨‍💻 Author

**SUSHANTH BANDARUPALLI**

🎓 B.Tech – Information Technology

💻 Software Developer | Machine Learning Enthusiast 

🐙 GitHub: https://github.com/sushanthbandarupalli

🔗 LinkedIn: https://linkedin.com/in/sushanth-bandarupalli-18019b259/

---

# ⭐ Support

If you found this project useful, consider giving it a ⭐ on GitHub.

It helps others discover the project and supports future development.

---

# 📜 License

This project is intended for educational, research, and learning purposes.
