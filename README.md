# YOLO Camera Tracker

**Build, Program & Test an AI-Powered Camera Tracker**

An educational robotics project developed for the HKU Global Engineering Alliance Training AI Workshop.

This project combines mechanical engineering, embedded systems, computer vision, and artificial intelligence to build a camera that automatically follows a person as they move.

Using a Raspberry Pi, ESP32 servo driver, two STS3215 servo motors, and a USB camera, the tracker detects a person's head using YOLO and moves the camera to keep the target centred in the image.

The project also introduces students to training their own YOLO object detection models using custom image datasets.

---

## Project Overview

The YOLO Camera Tracker is designed to demonstrate how artificial intelligence can interact with the physical world.

The system combines three main capabilities:

- **Object Detection:** Identify objects and locate them within an image using YOLO.
- **Object Tracking:** Follow a detected target across consecutive video frames.
- **Camera Control:** Automatically adjust the camera's orientation using servo motors.

The project begins with a ready-trained YOLO model to demonstrate person tracking and helmet detection. Students then collect and label their own images, train a custom detector, and evaluate its performance.

### Project Objectives

By completing this project, students will learn to:

1. Assemble a two-axis camera tracking mechanism.
2. Understand the fundamentals of computer vision and YOLO object detection.
3. Program a Raspberry Pi to process camera images and control servo motors.
4. Train and evaluate a custom YOLO object detection model.
5. Apply AI and robotics to solve real-world problems.

**Estimated workshop duration:** 6–9 hours.

---

## System Architecture

The tracker consists of a mechanical assembly, an embedded control system, and an AI vision system.

### Hardware

| Component | Description |
|---|---|
| Raspberry Pi | Main computer responsible for camera processing, YOLO inference, and tracking decisions. |
| ESP32 Servo Driver | Receives movement commands from the Raspberry Pi and drives the servo motors. |
| STS3215 Servo Motor 1 | Controls the horizontal rotation of the camera (yaw). |
| STS3215 Servo Motor 2 | Controls the vertical tilt of the camera (pitch). |
| USB Camera | Captures live video for object detection and tracking. |
| 3D-Printed Components | Mechanical mounts, gears, camera housing, and control box. |
| Bearing | Supports the rotating base mechanism. |

### Software

| Software / Framework | Purpose |
|---|---|
| Python | Main programming language for the tracking application. |
| YOLO | Object detection and target localisation. |
| OpenCV | Camera image processing and video handling. |
| Raspberry Pi OS | Operating system for the Raspberry Pi. |
| ESP32 Firmware | Servo control and communication with the Raspberry Pi. |

The project uses a YOLO model for object detection and a separate tracking and control process to follow the target.

### System Workflow

```text
USB Camera
    |
    v
Raspberry Pi
    |
    v
YOLO Object Detection
    |
    v
Target Selection and Tracking
    |
    v
Camera Position Error
    |
    v
Servo Control Commands
    |
    v
ESP32 Servo Driver
    |
    v
STS3215 Servo Motors
    |
    v
Camera Reorientation
```

The camera continuously captures images. The Raspberry Pi detects the target and calculates its position relative to the centre of the image.

The system then commands the servo motors to reduce the position error, allowing the camera to follow the target.

---

## Mechanical Design

The tracker uses a two-axis gimbal mechanism.

### 1. Yaw Mechanism

The yaw mechanism rotates the camera horizontally.

- Controlled by Servo Motor 1.
- Uses a geared rotating base.
- Allows the camera to turn left and right.

### 2. Pitch Mechanism

The pitch mechanism tilts the camera vertically.

- Controlled by Servo Motor 2.
- Supports upward and downward camera movement.
- Holds the USB camera inside the camera housing.

The mechanical structure is assembled using 3D-printed parts, screws, and a bearing.

---

## Workshop Workflow

The workshop is divided into five main parts.

### Part 1 — Introduction and Preparation

Students are introduced to artificial intelligence, machine learning, deep learning, computer vision, and object detection.

The team checks the hardware kit, identifies the servo motors, and learns the basic principles of mechanical assembly and teamwork.

### Part 2 — Assemble the Tracker

The tracker is assembled in stages:

1. Build the yaw mechanism.
2. Build the pitch mechanism and camera housing.
3. Integrate the yaw and pitch assemblies.
4. Install the Raspberry Pi and ESP32 servo driver.
5. Connect the camera and servo motors.
6. Complete the mechanical and electrical integration.

The completed tracker provides two degrees of rotational freedom.

### Part 3 — Program and Test the Tracker

A ready-trained YOLO model is used to demonstrate object detection and tracking.

Students will:

- Calibrate the camera's initial position.
- Run the YOLO tracking application.
- Follow a person's head using the camera.
- Test helmet detection.
- Observe how the tracker responds to target movement.
- Experiment with the proportional control gain (PID-related tuning).

### Part 4 — Train Your Own YOLO Model

Students create a custom object detection dataset.

The workflow is:

1. Collect images of a chosen object.
2. Label the objects using bounding boxes.
3. Prepare the dataset for training.
4. Train a YOLO model using Ultralytics.
5. Evaluate the model using training and validation results.
6. Test the trained model on new images.

The objective is to understand the complete AI development process, from collecting data to evaluating a trained model.

### Part 5 — Real-World Applications

Students propose an application of their camera tracker to solve a real-world problem.

Each team presents a five-minute pitch followed by a three-minute Q&A session.

A live demonstration is optional.

---

## Getting Started

### Hardware Requirements

The complete tracker requires:

- Raspberry Pi with Raspberry Pi OS.
- ESP32 servo driver.
- Two STS3215 servo motors.
- USB camera.
- 3D-printed tracker assembly.
- USB-C data cable.
- Raspberry Pi power adapter.
- 12 V servo power adapter.

### Software Environment

Set up the Raspberry Pi with a Python virtual environment and the packages used by the gimbal controller and tracker.

#### 1. Install Python tools

Open a terminal on the Raspberry Pi and run:

```bash
sudo apt update
sudo apt install -y python3-pip python3-venv
```

#### 2. Create and activate the virtual environment

```bash
mkdir -p ~/gimbal
cd ~/gimbal
python3 -m venv .venv
source .venv/bin/activate
```

Run the following package installation commands while the virtual environment is active:

```bash
python -m pip install ftservo-python-sdk pyserial
python -m pip install ultralytics opencv-python numpy
```

#### 3. Add the gimbal controller and calibrate the servos

Copy `gimbal_controller.py` into `~/gimbal/`, connect the servo controller, and run:

```bash
cd ~/gimbal
source .venv/bin/activate
python gimbal_controller.py --calibrate-only
```

#### 4. Run the tracker

```bash
cd ~/gimbal
source .venv/bin/activate
python3 yolotracker.py
```

The application uses the camera feed to detect and track the target, then sends movement commands to the ESP32 servo driver.

To close the camera application, press `q` while the camera window is active.

**Note:** Connect the camera and servo hardware before running the relevant programs. The gimbal calibration command calibrates the servos; `yolotracker.py` starts the camera-tracking application.

---

## Custom YOLO Model Training

The project introduces students to the object detection training workflow using Ultralytics YOLO.

### Dataset Preparation

The dataset should contain images of the object to be detected, with each object labelled using a bounding box.

The dataset is divided into training and validation sets.

### Training

The model is trained using the collected and labelled images.

Students can observe:

- Training loss.
- Validation loss.
- Mean Average Precision (mAP).
- The effect of dataset size and image quality on model performance.

### Evaluation

The trained model is tested on images that were not used during training.

Students are encouraged to examine detection accuracy, missed detections, incorrect detections, and the quality of the predicted bounding boxes.

The workshop emphasises evaluating the model using the overall trend of the training and validation results rather than relying on a single training epoch.

---

## Safety

Please follow these safety precautions when assembling and operating the tracker:

- Keep fingers away from gears and moving mechanical components when the motors are powered.
- Switch off the power before connecting or disconnecting cables.
- Check all mechanical connections before operating the tracker.
- Avoid overtightening screws, as this may damage the 3D-printed components.
- Seek assistance from the teaching team if the tracker behaves unexpectedly.

---

## Learning Outcomes

This project provides hands-on experience in:

- Mechanical design and assembly.
- Embedded systems and servo control.
- Python programming.
- Computer vision and object detection.
- AI model training and evaluation.
- System integration and engineering teamwork.

The project demonstrates how AI, electronics, and mechanical engineering can be combined to create an intelligent robotic system.

---

## Acknowledgements

This project is based on the workshop:

**HKU Global Engineering Alliance Training | AI Workshop | Build, Program & Test a YOLO Camera Tracker**

Developed for educational purposes by the HKU Faculty of Engineering, with support from the HKU Admissions Office.

Special thanks to the students, teaching team, and workshop participants for their contributions to the project.

---

## License

A license has not yet been specified for this repository.

Please refer to the repository's license file once one has been added.
