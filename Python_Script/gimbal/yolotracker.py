import cv2
import torch
from ultralytics import YOLO
import time
import math
from collections import deque
import numpy as np
import sys
import os

sys.path.append("..")
from scservo_sdk import *


class SimpleHeadTrackingSystem:
    def __init__(self, model_path='best.pt', port='/dev/ttyUSB0', servo_ids=[1, 2], 
                 frame_width=1280, frame_height=720):
        print("=" * 70)
        print("PID CONTROLLER HEAD TRACKING - NO OVERSHOOT")
        print("=" * 70)

        # Load model
        self.model = YOLO(model_path)
        self.model.amp = False
        self.model.fuse()
        
        print("Model class names: ", self.model.names)

        # Camera settings
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.frame_center_x = self.frame_width // 2
        self.frame_center_y = self.frame_height // 2

        # Servo limits
        self.servo_horizontal_min = 0
        self.servo_horizontal_max = 4095
        self.servo_horizontal_start = 2048
        self.current_servo_horizontal = self.servo_horizontal_start

        self.servo_vertical_min = 0
        self.servo_vertical_max = 4095
        self.servo_vertical_start = 2048
        self.current_servo_vertical = self.servo_vertical_start

        # Servo movement settings
        self.moving_speed = 4095
        self.moving_acc = 255
        
        # PID CONTROLLER SETTINGS
        self.deadzone = 30  # Pixels from center where no movement occurs (reduced for PID)
        
        # PID Gains (Tune these for optimal performance)
        self.kp_x = 0.2      # Proportional gain for horizontal (increased for faster response)
        self.ki_x = 0      # Integral gain for horizontal (eliminates steady-state error)
        self.kd_x = 0      # Derivative gain for horizontal (dampens oscillations)
        
        self.kp_y = 0.2      # Proportional gain for vertical
        self.ki_y = 0     # Integral gain for vertical
        self.kd_y = 0      # Derivative gain for vertical
        
        # PID variables
        self.integral_x = 0
        self.integral_y = 0
        self.prev_error_x = 0
        self.prev_error_y = 0
        self.integral_limit = 100  # Anti-windup limit
        
        # PID output limits (maximum steps per frame)
        self.max_output_x = 800    # Max horizontal movement per frame
        self.max_output_y = 800    # Max vertical movement per frame
        
        # Smoothing after PID (optional)
        self.smoothing_factor = 0.3  # Less smoothing needed with PID
        self.target_horizontal = self.current_servo_horizontal
        self.target_vertical = self.current_servo_vertical
        
        # Direction control
        self.reverse_horizontal = True
        self.reverse_vertical = True
        
        self.debug = True
        
        self.horizontal_servo_id = servo_ids[0]
        self.vertical_servo_id = servo_ids[1]
        
        # Initialize servos
        self.init_servos(port)

    def init_servos(self, port):
        try:
            self.portHandler = PortHandler(port)
            self.packetHandler = sms_sts(self.portHandler)

            if not self.portHandler.openPort():
                raise Exception("Failed to open port")

            if not self.portHandler.setBaudRate(115200):
                raise Exception("Failed to set baudrate")

            self.move_horizontal(self.servo_horizontal_start)
            self.move_vertical(self.servo_vertical_start)
            time.sleep(0.5)

        except Exception as e:
            print(f"Error initializing servos: {e}")
            raise

    def move_servo(self, servo_id, position):
        try:
            comm_result, error = self.packetHandler.WritePosEx(
                servo_id, position, self.moving_speed, self.moving_acc
            )
            return comm_result == COMM_SUCCESS and error == 0
        except:
            return False

    def move_horizontal(self, target_steps):
        target_steps = max(self.servo_horizontal_min, min(self.servo_horizontal_max, target_steps))
        
        if self.move_servo(self.horizontal_servo_id, target_steps):
            self.current_servo_horizontal = target_steps
            if self.debug:
                print(f"  → Horizontal: {self.current_servo_horizontal}")
            return True
        return False

    def move_vertical(self, target_steps):
        target_steps = max(self.servo_vertical_min, min(self.servo_vertical_max, target_steps))
        
        if self.move_servo(self.vertical_servo_id, target_steps):
            self.current_servo_vertical = target_steps
            if self.debug:
                print(f"  → Vertical: {self.current_servo_vertical}")
            return True
        return False

    def pid_control(self, error_x, error_y, dt=1.0):
        """
        PID controller for smooth and accurate tracking
        Returns: delta_x, delta_y (steps to move)
        """
        
        # HORIZONTAL PID
        if abs(error_x) > self.deadzone:
            # Proportional term
            p_term_x = self.kp_x * error_x
            
            # Integral term (with anti-windup)
            self.integral_x += error_x * dt
            self.integral_x = max(-self.integral_limit, min(self.integral_limit, self.integral_x))
            i_term_x = self.ki_x * self.integral_x
            
            # Derivative term
            derivative_x = (error_x - self.prev_error_x) / dt
            d_term_x = self.kd_x * derivative_x
            
            # Calculate output
            output_x = p_term_x + i_term_x + d_term_x
            
            # Limit output
            output_x = max(-self.max_output_x, min(self.max_output_x, output_x))
            
            if self.debug:
                print(f"  PID H - P:{p_term_x:.1f} I:{i_term_x:.1f} D:{d_term_x:.1f} Out:{output_x:.1f}")
        else:
            # Reset integral when in deadzone to prevent windup
            self.integral_x = 0
            output_x = 0
            
            # Decay derivative
            self.prev_error_x = error_x * 0.9
        
        # VERTICAL PID
        if abs(error_y) > self.deadzone:
            # Proportional term
            p_term_y = self.kp_y * error_y
            
            # Integral term (with anti-windup)
            self.integral_y += error_y * dt
            self.integral_y = max(-self.integral_limit, min(self.integral_limit, self.integral_y))
            i_term_y = self.ki_y * self.integral_y
            
            # Derivative term
            derivative_y = (error_y - self.prev_error_y) / dt
            d_term_y = self.kd_y * derivative_y
            
            # Calculate output
            output_y = p_term_y + i_term_y + d_term_y
            
            # Limit output
            output_y = max(-self.max_output_y, min(self.max_output_y, output_y))
            
            if self.debug:
                print(f"  PID V - P:{p_term_y:.1f} I:{i_term_y:.1f} D:{d_term_y:.1f} Out:{output_y:.1f}")
        else:
            # Reset integral when in deadzone
            self.integral_y = 0
            output_y = 0
            
            # Decay derivative
            self.prev_error_y = error_y * 0.9
        
        # Store errors for next iteration
        self.prev_error_x = error_x
        self.prev_error_y = error_y
        
        # Apply direction reversal if needed
        if self.reverse_horizontal:
            output_x = -output_x
        if self.reverse_vertical:
            output_y = -output_y
        
        return output_x, output_y

    def track_head_pid(self, head_center_x, head_center_y):
        """
        Track head using PID controller
        """
        
        # Calculate error from center (in pixels)
        error_x = head_center_x - self.frame_center_x
        error_y = head_center_y - self.frame_center_y
        
        if self.debug:
            print(f"  Head: ({head_center_x:.0f}, {head_center_y:.0f})")
            print(f"  Error: ({error_x:.0f}, {error_y:.0f})")
        
        # Check if target is in deadzone
        if abs(error_x) <= self.deadzone and abs(error_y) <= self.deadzone:
            if self.debug:
                print(f"  ✓ Target in deadzone - no movement needed")
            # Reset PID variables when centered
            self.integral_x = 0
            self.integral_y = 0
            return False, False
        
        # Calculate PID output
        delta_x, delta_y = self.pid_control(error_x, error_y)
        
        # If no movement needed
        if abs(delta_x) < 0.5 and abs(delta_y) < 0.5:
            return False, False
        
        moved_h = False
        moved_v = False
        
        # Apply movement for horizontal
        if abs(delta_x) > 0:
            self.target_horizontal = self.current_servo_horizontal + delta_x
            self.target_horizontal = max(self.servo_horizontal_min, min(self.servo_horizontal_max, self.target_horizontal))
            
            # Apply smoothing (optional - reduces jitter)
            smoothed_horizontal = int(self.current_servo_horizontal * (1 - self.smoothing_factor) + 
                                     self.target_horizontal * self.smoothing_factor)
            
            if smoothed_horizontal != self.current_servo_horizontal:
                moved_h = self.move_horizontal(smoothed_horizontal)
        
        # Apply movement for vertical
        if abs(delta_y) > 0:
            self.target_vertical = self.current_servo_vertical + delta_y
            self.target_vertical = max(self.servo_vertical_min, min(self.servo_vertical_max, self.target_vertical))
            
            # Apply smoothing (optional - reduces jitter)
            smoothed_vertical = int(self.current_servo_vertical * (1 - self.smoothing_factor) + 
                                   self.target_vertical * self.smoothing_factor)
            
            if smoothed_vertical != self.current_servo_vertical:
                moved_v = self.move_vertical(smoothed_vertical)
        
        return moved_h, moved_v

    def process_frame(self, frame):
        height, width = frame.shape[:2]
        
        # Run detection - KEEPING imgsz=100 as requested
        results = self.model(
            frame,
            imgsz=128,  # Keeping as 100 per your request
            verbose=False,
            conf=0.4
        )
        
        # Store all detections (both helmet and no helmet)
        persons = []
        
        if len(results) > 0 and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width, x2), min(height, y2)
                
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2
                area = (x2 - x1) * (y2 - y1)
                
                # Class 0 = head (no helmet), Class 1 = helmet
                if cls_id == 0:  # Head without helmet
                    persons.append({
                        'bbox': (x1, y1, x2, y2),
                        'center': (center_x, center_y),
                        'confidence': conf,
                        'area': area,
                        'has_helmet': False,
                        'label': 'NO HELMET'
                    })
                elif cls_id == 1:  # Person with helmet
                    persons.append({
                        'bbox': (x1, y1, x2, y2),
                        'center': (center_x, center_y),
                        'confidence': conf,
                        'area': area,
                        'has_helmet': True,
                        'label': 'HELMET DETECTED'
                    })
        
        # Select target: ONLY people WITHOUT helmets (violators)
        violators = [p for p in persons if not p['has_helmet']]
        target_person = None
        if violators:
            # Track the largest violator (closest to camera)
            target_person = max(violators, key=lambda p: p['area'])
        
        # Track using PID controller
        motor_moved = False
        if target_person:
            center_x, center_y = target_person['center']
            if self.debug:
                print(f"\n[TRACKING] No Helmet Detected! Tracking violator with PID...")
            moved_h, moved_v = self.track_head_pid(center_x, center_y)
            motor_moved = moved_h or moved_v
        else:
            if self.debug and len(persons) > 0:
                print(f"\n[MONITORING] All persons have helmets - no tracking needed")
            elif self.debug:
                print(f"\n[SCANNING] No persons detected")
            # Reset PID when no target
            self.integral_x = 0
            self.integral_y = 0
            self.prev_error_x = 0
            self.prev_error_y = 0
        
        # Draw annotations
        frame = self.draw_annotations(frame, persons, target_person, motor_moved)
        
        return frame, target_person is not None
    
    def draw_annotations(self, frame, persons, target_person, motor_moved):
        height, width = frame.shape[:2]
        
        # Draw all detected persons
        for person in persons:
            x1, y1, x2, y2 = person['bbox']
            conf = person['confidence']
            has_helmet = person['has_helmet']
            
            # Choose color based on helmet status and tracking status
            if target_person and person == target_person:
                color = (0, 255, 255)  # Yellow for tracked violator
                thickness = 3
                label = f"TRACKING - {person['label']}! ({conf:.2f})"
            elif has_helmet:
                color = (0, 255, 0)    # Green for helmet detected
                thickness = 2
                label = f"{person['label']} ({conf:.2f})"
            else:
                color = (0, 0, 255)    # Red for no helmet (violator)
                thickness = 2
                label = f"{person['label']}! ({conf:.2f})"
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Draw label background
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(frame, (x1, y1 - 30), (x1 + label_size[0], y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            
            # Draw center point
            cx, cy = int(person['center'][0]), int(person['center'][1])
            cv2.circle(frame, (cx, cy), 5, color, -1)
            
            # If this is the tracked person, draw line to center
            if target_person and person == target_person:
                cv2.line(frame, (cx, cy), 
                        (self.frame_center_x, self.frame_center_y), 
                        (0, 255, 255), 2)
        
        # Draw center target zone
        cv2.circle(frame, (self.frame_center_x, self.frame_center_y), 15, (255, 0, 0), 2)
        cv2.line(frame, (self.frame_center_x - 30, self.frame_center_y), 
                (self.frame_center_x + 30, self.frame_center_y), (255, 0, 0), 2)
        cv2.line(frame, (self.frame_center_x, self.frame_center_y - 30), 
                (self.frame_center_x, self.frame_center_y + 30), (255, 0, 0), 2)
        
        # Draw deadzone
        cv2.rectangle(frame,
                     (self.frame_center_x - self.deadzone, self.frame_center_y - self.deadzone),
                     (self.frame_center_x + self.deadzone, self.frame_center_y + self.deadzone),
                     (0, 255, 0), 2)
        cv2.putText(frame, "DEADZONE", 
                   (self.frame_center_x - 40, self.frame_center_y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
        # Statistics panel
        panel_y = 80
        total_persons = len(persons)
        helmets_on = sum(1 for p in persons if p['has_helmet'])
        violations = total_persons - helmets_on
        
        cv2.putText(frame, f"TOTAL: {total_persons}", (10, panel_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"SAFE (Helmet): {helmets_on}", (10, panel_y + 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"VIOLATIONS: {violations}", (10, panel_y + 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        if target_person:
            cv2.putText(frame, "STATUS: PID TRACKING VIOLATOR", (10, panel_y + 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        elif violations > 0:
            cv2.putText(frame, "STATUS: VIOLATION DETECTED", (10, panel_y + 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            cv2.putText(frame, "STATUS: ALL SAFE", (10, panel_y + 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Show PID info
        cv2.putText(frame, f"PID Gains - H: P={self.kp_x:.2f} I={self.ki_x:.3f} D={self.kd_x:.2f}", 
                   (10, panel_y + 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        cv2.putText(frame, f"PID Gains - V: P={self.kp_y:.2f} I={self.ki_y:.3f} D={self.kd_y:.2f}", 
                   (10, panel_y + 140),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        
        # Show PID integral values
        cv2.putText(frame, f"Integral H: {self.integral_x:.1f} | V: {self.integral_y:.1f}", 
                   (10, panel_y + 160),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        
        # Show resolution info
        cv2.putText(frame, f"Resolution: {width}x{height}", (10, panel_y + 180),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        
        h_angle = (self.current_servo_horizontal / 2100.0) * 180.0
        v_angle = 45 + ((self.current_servo_vertical - 500) / 1000.0) * 90.0
        cv2.putText(frame, f"Pan: {h_angle:.0f}°", (10, panel_y + 200),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        cv2.putText(frame, f"Tilt: {v_angle:.0f}°", (10, panel_y + 220),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        if motor_moved:
            cv2.putText(frame, ">> PID MOVING <<", (width - 180, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Instructions
        cv2.putText(frame, " +/- : PID Gains | p: Tune PID | r: Reset | q: Quit", 
                   (10, height - 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Legend
        cv2.putText(frame, "Legend: 🟢=Helmet 🟡=Tracking 🔴=No Helmet", 
                   (width - 350, height - 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        # Make the window resizable
        cv2.namedWindow('PID Helmet Detection & Tracking System', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('PID Helmet Detection & Tracking System', 1280, 720)
        
        return frame
    
    def run(self, camera_index=0):
        print("\n" + "=" * 70)
        print("PID HELMET DETECTION & TRACKING SYSTEM")
        print(f"Camera Resolution: {self.frame_width}x{self.frame_height}")
        print("=" * 70)
        print("\nHow PID Controller Works:")
        print("  • P (Proportional): Responds to current error - higher = faster response")
        print("  • I (Integral): Eliminates steady-state error - helps center precisely")
        print("  • D (Derivative): Dampens oscillations - prevents overshoot")
        print("\nTracking Logic:")
        print("  • DETECTS: All persons (with and without helmets)")
        print("  • TRACKS: ONLY persons WITHOUT helmets using PID")
        print("  • IGNORES: Persons wearing helmets (no camera movement)")
        print("\nVisual Guide:")
        print("  🟢 GREEN Box = Person WITH Helmet (Safe - No Tracking)")
        print("  🔴 RED Box = Person WITHOUT Helmet (Violation - Will Track)")
        print("  🟡 YELLOW Box = Currently Tracking Violator with PID")
        print("\nPID Tuning Controls:")
        print("  'p' - Enter PID tuning mode")
        print("  '1' - Increase Kp   '2' - Decrease Kp")
        print("  '3' - Increase Ki   '4' - Decrease Ki")
        print("  '5' - Increase Kd   '6' - Decrease Kd")
        print("  'h' - Switch horizontal axis  'v' - Switch vertical axis")
        print("  'r' - Reset PID values to default")
        print("  'q' - Quit")
        print("=" * 70 + "\n")
        
        cap = cv2.VideoCapture(camera_index)
        
        # Try to set higher resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        
        # Check what resolution was actually set
        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        if actual_width != self.frame_width or actual_height != self.frame_height:
            print(f"Warning: Camera doesn't support {self.frame_width}x{self.frame_height}")
            print(f"Using actual resolution: {actual_width}x{actual_height}")
            self.frame_width = actual_width
            self.frame_height = actual_height
            self.frame_center_x = self.frame_width // 2
            self.frame_center_y = self.frame_height // 2
        
        if not cap.isOpened():
            print(f"Error: Cannot open camera {camera_index}")
            return
        
        frame_count = 0
        start_time = time.time()
        
        # PID tuning mode variables
        tuning_mode = False
        tuning_axis = 'h'  # 'h' for horizontal, 'v' for vertical
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to grab frame")
                    break
                
                processed_frame, tracking_active = self.process_frame(frame)
                
                frame_count += 1
                if frame_count % 30 == 0:
                    elapsed = time.time() - start_time
                    fps = 30 / elapsed if elapsed > 0 else 30
                    start_time = time.time()
                    cv2.putText(processed_frame, f"FPS: {fps:.1f}", (10, 40),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Show tuning mode indicator
                if tuning_mode:
                    cv2.putText(processed_frame, f"PID TUNING MODE - {tuning_axis.upper()} AXIS", 
                               (width//2 - 200, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    
                    # Show current gains
                    if tuning_axis == 'h':
                        cv2.putText(processed_frame, f"Kp={self.kp_x:.2f} Ki={self.ki_x:.3f} Kd={self.kd_x:.2f}", 
                                   (width//2 - 150, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                    else:
                        cv2.putText(processed_frame, f"Kp={self.kp_y:.2f} Ki={self.ki_y:.3f} Kd={self.kd_y:.2f}", 
                                   (width//2 - 150, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                
                cv2.imshow('PID Helmet Detection & Tracking System', processed_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('d'):
                    self.debug = not self.debug
                    print(f"Debug: {'ON' if self.debug else 'OFF'}")
                elif key == ord('p'):
                    tuning_mode = not tuning_mode
                    print(f"PID Tuning Mode: {'ON' if tuning_mode else 'OFF'}")
                elif key == ord('h') and tuning_mode:
                    tuning_axis = 'h'
                    print("Tuning Horizontal Axis")
                elif key == ord('v') and tuning_mode:
                    tuning_axis = 'v'
                    print("Tuning Vertical Axis")
                elif tuning_mode:
                    if key == ord('1'):
                        if tuning_axis == 'h':
                            self.kp_x = min(1.0, self.kp_x + 0.05)
                            print(f"Horizontal Kp: {self.kp_x:.2f}")
                        else:
                            self.kp_y = min(1.0, self.kp_y + 0.05)
                            print(f"Vertical Kp: {self.kp_y:.2f}")
                    elif key == ord('2'):
                        if tuning_axis == 'h':
                            self.kp_x = max(0.05, self.kp_x - 0.05)
                            print(f"Horizontal Kp: {self.kp_x:.2f}")
                        else:
                            self.kp_y = max(0.05, self.kp_y - 0.05)
                            print(f"Vertical Kp: {self.kp_y:.2f}")
                    elif key == ord('3'):
                        if tuning_axis == 'h':
                            self.ki_x = min(0.1, self.ki_x + 0.005)
                            print(f"Horizontal Ki: {self.ki_x:.3f}")
                        else:
                            self.ki_y = min(0.1, self.ki_y + 0.005)
                            print(f"Vertical Ki: {self.ki_y:.3f}")
                    elif key == ord('4'):
                        if tuning_axis == 'h':
                            self.ki_x = max(0.0, self.ki_x - 0.005)
                            print(f"Horizontal Ki: {self.ki_x:.3f}")
                        else:
                            self.ki_y = max(0.0, self.ki_y - 0.005)
                            print(f"Vertical Ki: {self.ki_y:.3f}")
                    elif key == ord('5'):
                        if tuning_axis == 'h':
                            self.kd_x = min(0.5, self.kd_x + 0.02)
                            print(f"Horizontal Kd: {self.kd_x:.2f}")
                        else:
                            self.kd_y = min(0.5, self.kd_y + 0.02)
                            print(f"Vertical Kd: {self.kd_y:.2f}")
                    elif key == ord('6'):
                        if tuning_axis == 'h':
                            self.kd_x = max(0.0, self.kd_x - 0.02)
                            print(f"Horizontal Kd: {self.kd_x:.2f}")
                        else:
                            self.kd_y = max(0.0, self.kd_y - 0.02)
                            print(f"Vertical Kd: {self.kd_y:.2f}")
                elif key == ord('r'):
                    # Reset PID values to default
                    self.kp_x = 0.25
                    self.ki_x = 0.01
                    self.kd_x = 0.08
                    self.kp_y = 0.20
                    self.ki_y = 0.008
                    self.kd_y = 0.06
                    self.integral_x = 0
                    self.integral_y = 0
                    self.prev_error_x = 0
                    self.prev_error_y = 0
                    print("\n🔄 PID values reset to default")
                    print(f"Horizontal: Kp={self.kp_x}, Ki={self.ki_x}, Kd={self.kd_x}")
                    print(f"Vertical: Kp={self.kp_y}, Ki={self.ki_y}, Kd={self.kd_y}")
                elif key == ord('r') and not tuning_mode:
                    print("\n🔄 Resetting servos to center...")
                    self.current_speed_h = 0
                    self.current_speed_v = 0
                    self.move_horizontal(self.servo_horizontal_start)
                    self.move_vertical(self.servo_vertical_start)
                    time.sleep(0.3)
                
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.portHandler.closePort()
            print("\n✅ System shutdown complete")


if __name__ == "__main__":
    import sys
    
    port = '/dev/ttyUSB0'
    resolution = '720p'  # Default
    
    if len(sys.argv) > 1:
        port = sys.argv[1]
    if len(sys.argv) > 2:
        resolution = sys.argv[2]
    
    # Set resolution based on argument
    if resolution == '1080p':
        frame_width, frame_height = 1920, 1080
    elif resolution == '720p':
        frame_width, frame_height = 1280, 720
    elif resolution == '480p':
        frame_width, frame_height = 640, 480
    else:
        frame_width, frame_height = 1280, 720
    
    print(f"Using serial port: {port}")
    print(f"Target resolution: {frame_width}x{frame_height}")
    
    try:
        tracker = SimpleHeadTrackingSystem(
            model_path='best.pt', 
            port=port, 
            servo_ids=[1, 2],
            frame_width=frame_width,
            frame_height=frame_height
        )
        tracker.run(camera_index=0)
        
    except KeyboardInterrupt:
        print("\n⚠️ Program interrupted")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
