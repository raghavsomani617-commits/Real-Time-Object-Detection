# Real-Time Object Detection using YOLO and OpenCV

## About the Project
An AI-based computer vision project that detects multiple objects in images using a pretrained YOLO11n model.

## Features
- Multiple object detection
- Bounding box visualization
- Confidence score extraction
- CSV detection report generation
- Annotated image output

## Technologies
- Python
- YOLO11n
- OpenCV
- PyTorch
- NumPy
- Pandas
- Matplotlib

## Project Files
- `01_Object_Detection_Setup.ipynb` – Main Google Colab notebook
- `object_detection_report.csv` – Detection results
- `detected_output.jpg` – Annotated output image

## Model Details
- Model: YOLO11n
- Task: Object Detection
- Confidence threshold: 0.25
- Dataset: Pretrained model weights

## How to Run
1. Open the notebook in Google Colab.
2. Install the required libraries.
3. Load the YOLO model.
4. Upload an input image.
5. Execute the detection cells.
6. View the annotated output.

## Future Improvements
- Real-time webcam detection
- Object tracking
- Object counting
- FPS calculation
- Streamlit dashboard

## Project Status
Initial image-based object detection completed.

## Author
B.Tech Robotics and Artificial Intelligence Engineering Student
## Real-Time Webcam Detection

The project supports live object detection using a webcam.

### Features
- Live object detection using YOLO11n
- Bounding box visualization
- Total object counting
- Category-wise object counting
- FPS monitoring

### Run Locally

```bash
pip install -r requirements.txt
python webcam_detection.py
```

---
---

## Project Demo

### Real-Time Object Detection

![Real-Time Object Detection Demo](object-detection-demo.png)

*Live webcam-based object detection using YOLO with bounding boxes, confidence scores, and object counting.*
