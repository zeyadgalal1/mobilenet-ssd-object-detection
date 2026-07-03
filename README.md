# MobileNet-SSD Object Detection using OpenCV

![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## Overview

This project is an AI-powered object detection application built with **Python**, **OpenCV**, and the **MobileNet-SSD** deep learning model. It detects and classifies multiple objects in an image, draws bounding boxes around detected objects, and displays the confidence score for each prediction.

The application automatically downloads the required MobileNet-SSD model files if they are not available locally, making the setup process simple and user-friendly.

---

## Features

- Automatic download of MobileNet-SSD model files
- Image selection through a graphical file browser
- Object detection using OpenCV's Deep Neural Network (DNN) module
- Confidence-based filtering (default threshold: 80%)
- Bounding box visualization
- Object labels with confidence percentages
- Saves the annotated output image automatically
- Console summary of accepted and rejected detections

---

## Technologies Used

- Python 3
- OpenCV
- NumPy
- MobileNet-SSD
- Tkinter
- Caffe Deep Learning Model

---

## Supported Object Classes

The MobileNet-SSD model can detect the following classes:

- Person
- Car
- Bus
- Bicycle
- Motorbike
- Aeroplane
- Boat
- Bird
- Bottle
- Cat
- Dog
- Horse
- Cow
- Sheep
- Chair
- Sofa
- Dining Table
- TV Monitor
- Train
- Potted Plant

---

## Project Structure

```
mobilenet-ssd-object-detection/
│
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── sample_images/
│   └── sample.jpg
└── output/
    └── detection_output.jpg
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/mobilenet-ssd-object-detection.git
cd mobilenet-ssd-object-detection
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## How to Run

Run the application:

```bash
python object_detection.py
```

The program will:

1. Check if the MobileNet-SSD model exists.
2. Download the model automatically if necessary.
3. Open a file browser.
4. Allow you to select an image.
5. Perform object detection.
6. Display the detection results.
7. Save the annotated image as:

```
detection_output.jpg
```

---

## Detection Pipeline

```
User Selects Image
        │
        ▼
Load Image using OpenCV
        │
        ▼
Resize Image (300 × 300)
        │
        ▼
Create Input Blob
        │
        ▼
Load MobileNet-SSD Model
        │
        ▼
Run Deep Learning Inference
        │
        ▼
Filter Detections by Confidence
        │
        ▼
Draw Bounding Boxes & Labels
        │
        ▼
Save and Display Output Image
```

---

## Example Output

The output image contains:

- Bounding boxes around detected objects
- Object class labels
- Confidence scores
- Saved automatically as `detection_output.jpg`

---

## Requirements

- Python 3.9 or later
- OpenCV
- NumPy
- Internet connection (only required for the first run to download the model)

---

## Future Improvements

- Real-time webcam object detection
- Video object detection
- Support for YOLO models
- GPU acceleration
- Custom confidence threshold selection
- Export detection results to JSON or CSV
- Object tracking across video frames

---

## Learning Objectives

This project demonstrates practical knowledge of:

- Computer Vision
- Deep Learning Inference
- OpenCV DNN Module
- Image Preprocessing
- Object Detection
- Bounding Box Generation
- Confidence Score Filtering
- Model Deployment in Python

---
