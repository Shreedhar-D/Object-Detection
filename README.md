# Object Detection Project

A comprehensive fruit detection system using YOLOv8 for real-time object detection across multiple mediums (webcam, images, and videos).

## Overview

This project implements a custom-trained YOLOv8 model to detect and classify three types of fruits: **apples**, **bananas**, and **oranges**. The system provides three detection modes with visual overlays showing bounding boxes, confidence scores, and object counts.


## Project Structure

```
Object-Detection/
├── detect.py               # Real-time webcam detection script
├── image_detect.py         # Single image detection script
├── video_detect.py         # Video file detection script
├── detection.ipynb         # Jupyter notebook with training pipeline
├── requirements.txt        # Project dependencies
├── dataset/               # Training and validation data
│   ├── data.yaml          # Dataset configuration
│   ├── train/             # Training dataset
│   │   ├── images/        # Training images (240 images)
│   │   └── labels/        # Training annotations
│   └── valid/             # Validation dataset
│       ├── images/        # Validation images
│       └── labels/        # Validation annotations
├── runs/                  # Training results and weights
│   └── detect/
│       └── train/
│           └── weights/
│               └── best.pt # Best trained model weights
├── yolov8n.pt            # Pre-trained YOLOv8 nano model
├── test.jpg              # Sample test image
├── test.mp4              # Sample test video
├── bus.jpg               # Sample bus image
├── output_detected.jpg   # Output from image detection
└── output_video.mp4      # Output from video detection
```

## Requirements

### Hardware
- NVIDIA GPU with CUDA support (recommended for training and fast inference)
- Webcam (for real-time detection)

### Software
- Python 3.8+
- CUDA 11.8 (for GPU acceleration)
- See `requirements.txt` for complete package list

## Installation

1. **Clone or download the project**
   ```bash
   cd Object-Detection
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv .venv
   ```

3. **Activate the virtual environment**
   - Windows:
     ```bash
     .venv\Scripts\activate
     ```
   - Linux/Mac:
     ```bash
     source .venv/bin/activate
     ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Verify CUDA installation** (optional but recommended)
   ```python
   import torch
   print(torch.cuda.is_available())  # Should return True
   print(torch.cuda.get_device_name(0))
   ```

6. ** How to Run **
### 1. Webcam Detection
python detect.py

### 2. Image Detection
python image_detect.py

### 3. Video Detection
python video_detect.py
