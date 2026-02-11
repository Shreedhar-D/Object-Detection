## Usage

### 1. Real-time Webcam Detection

Run live detection using your webcam:

```bash
python detect.py
```

- Press **'q'** to quit the application
- Displays real-time bounding boxes and object counts
- Works with any webcam connected to your computer

### 2. Image Detection

Detect objects in a single image:

```bash
python image_detect.py
```

- Processes `test.jpg` by default
- Saves annotated result to `output_detected.jpg`
- Displays detection results in a window
- Prints object counts to console

**To use your own image:**
- Replace `test.jpg` with your image, or
- Modify `image_path` variable in `image_detect.py`

### 3. Video Detection

Process a video file:

```bash
python video_detect.py
```

- Processes `test.mp4` by default
- Saves annotated video to `output_video.mp4`
- Shows real-time processing window
- Press **'q'** to stop processing early

**To use your own video:**
- Replace `test.mp4` with your video, or
- Modify `video_path` variable in `video_detect.py`

### 4. Training (Jupyter Notebook)

To train or retrain the model:

1. Open `detection.ipynb` in Jupyter Notebook or JupyterLab
2. Follow the cells sequentially:
   - Verify CUDA installation
   - Validate dataset structure
   - Load YOLOv8 model
   - Train the model
   - Evaluate performance

```bash
jupyter notebook detection.ipynb
```

## Model Details

- **Base Model**: YOLOv8 Nano (yolov8n.pt)
- **Classes**: 3 classes (apple, banana, orange)
- **Training**: 50 epochs at 640x640 image size
- **Batch Size**: 16
- **Device**: CUDA GPU (NVIDIA GeForce RTX 3050 Laptop GPU)
- **Dataset Size**: 240 training images + validation images

### Detection Parameters

- **Confidence Threshold**: 0.6 (60%)
- **IoU Threshold**: 0.6 (60%)
- **Image Size**: 640x640 pixels

## Dataset Configuration

The dataset follows YOLO format with the following structure:

**data.yaml:**
```yaml
train: train/images
val: valid/images

nc: 3
names: ['apple', 'banana', 'orange']
```

Each annotation file (.txt) contains:
- Class ID (0=apple, 1=banana, 2=orange)
- Normalized bounding box coordinates (x_center, y_center, width, height)

**Example annotation:**
```
0 0.4890625 0.50546875 0.9046875 0.8796875
```

## Color Scheme

The detection scripts use custom colors for each fruit:
- **Apple**: Red (BGR: 0, 0, 255)
- **Banana**: Yellow (BGR: 0, 255, 255)
- **Orange**: Orange (BGR: 0, 165, 255)
- **Default**: Green (BGR: 0, 255, 0)

## Performance

The model achieves reliable detection with:
- Real-time inference on GPU (~50ms per frame)
- High accuracy on trained fruit classes
- Robust to varying lighting conditions
- Handles multiple objects in same frame


## Dependencies

Key packages:
- `ultralytics==8.4.14` - YOLOv8 implementation
- `opencv-python==4.13.0.92` - Computer vision operations
- `torch==2.7.1+cu118` - Deep learning framework with CUDA
- `torchvision==0.22.1+cu118` - Vision utilities
- `numpy==2.4.2` - Numerical operations
- `matplotlib==3.10.8` - Visualization
- `pandas==3.0.0` - Data manipulation

