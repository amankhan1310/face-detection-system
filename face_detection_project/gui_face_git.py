import cv2
import os
import datetime
import pygame
from tkinter import Tk, Button, messagebox, simpledialog, Label
from deepface import DeepFace
from openpyxl import Workbook, load_workbook
import numpy as np
import time
import logging

import boto3
from botocore.exceptions import ClientError

# =========================
# Safe configuration
# =========================
AWS_S3_BUCKET_NAME = os.getenv("AWS_S3_BUCKET_NAME")
AWS_REGION = os.getenv("AWS_REGION", "eu-north-1")
DATASET_PATH = os.getenv("DATASET_PATH", "./local_s3_cache")
DING_SOUND_PATH = os.getenv("DING_SOUND_PATH", "./ding.mp3")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD")

logging.basicConfig(level=logging.INFO)

if AWS_S3_BUCKET_NAME:
    s3_client = boto3.client("s3", region_name=AWS_REGION)
else:
    s3_client = None

CIRCLE_CENTER = (320, 240)
CIRCLE_RADIUS = 150
present_employees = set()
known_embeddings = {}
beeped_employees = set()

pygame.mixer.init()
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def upload_file_to_s3(file_path_local, s3_object_key):
    if not s3_client or not AWS_S3_BUCKET_NAME:
        logging.error("S3 is not configured. Missing AWS_S3_BUCKET_NAME.")
        return False

    try:
        s3_client.upload_file(file_path_local, AWS_S3_BUCKET_NAME, s3_object_key)
        print(f"[S3] Uploaded {s3_object_key}")
        return True
    except ClientError as e:
        logging.error(f"[S3] Failed to upload {s3_object_key}: {e}")
        messagebox.showerror("S3 Error", f"Upload failed for {s3_object_key}. Check permissions/internet.")
        return False


def download_file_from_s3(s3_object_key, file_path_local):
    if not s3_client or not AWS_S3_BUCKET_NAME:
        logging.error("S3 is not configured. Missing AWS_S3_BUCKET_NAME.")
        return False

    try:
        s3_client.download_file(AWS_S3_BUCKET_NAME, s3_object_key, file_path_local)
        return True
    except ClientError as e:
        if e.response["Error"]["Code"] == "404":
            return False
        logging.error(f"[S3] Failed to download {s3_object_key}: {e}")
        return False


def sync_s3_to_local_cache():
    print("--- Starting S3 Sync to Local Cache ---")
    os.makedirs(DATASET_PATH, exist_ok=True)

    if not s3_client or not AWS_S3_BUCKET_NAME:
        messagebox.showerror("S3 Config Error", "AWS_S3_BUCKET_NAME is not set.")
        return

    try:
        response = s3_client.list_objects_v2(Bucket=AWS_S3_BUCKET_NAME)

        if "Contents" not in response:
            print("[S3] Bucket is empty. No faces to load.")
            return

        for obj in response["Contents"]:
            s3_key = obj["Key"]
            if s3_key.lower().endswith((".jpg", ".jpeg", ".png")):
                person_name = s3_key.split("/")[0]
                local_person_dir = os.path.join(DATASET_PATH, person_name)
                os.makedirs(local_person_dir, exist_ok=True)

                local_file_path = os.path.join(local_person_dir, os.path.basename(s3_key))

                if not os.path.exists(local_file_path):
                    download_file_from_s3(s3_key, local_file_path)

        print("--- S3 Sync Complete. Local cache is ready. ---")

    except ClientError as e:
        messagebox.showerror("S3 Sync Error", f"Could not sync S3 bucket: {e}. Check internet/credentials.")
        print(f"S3 Sync Error: {e}")


def save_attendance():
    date_str = datetime.datetime.now().strftime("%Y-%m-%d")
    filename = "attendance.xlsx"

    try:
        if os.path.exists(filename):
            workbook = load_workbook(filename)
        else:
            workbook = Workbook()
            workbook.remove(workbook.active)

        if date_str in workbook.sheetnames:
            sheet = workbook[date_str]
        else:
            sheet = workbook.create_sheet(title=date_str)
            sheet.append(["Name", "Time"])

        current_time = datetime.datetime.now().strftime("%H:%M:%S")
        existing_names = {row[0].value for row in sheet.iter_rows(min_row=2)}

        for name in present_employees:
            if name not in existing_names:
                sheet.append([name, current_time])
                print(f"Added {name} to attendance for {date_str} at {current_time}")

        workbook.save(filename)
        print(f"Attendance saved to {filename}")
    except Exception as e:
        print(f"ERROR: Could not save attendance to Excel file: {e}")
        messagebox.showerror("Save Error", f"Could not save attendance to Excel: {e}")


def check_face_in_circle(frame):
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray_frame, 1.2, 5, minSize=(150, 150))

    best_face_bbox = None
    max_face_area = 0

    for (x, y, w, h) in faces:
        face_center_x = x + w // 2
        face_center_y = y + h // 2
        distance_to_center = np.sqrt(
            (face_center_x - CIRCLE_CENTER[0]) ** 2
            + (face_center_y - CIRCLE_CENTER[1]) ** 2
        )

        if distance_to_center < CIRCLE_RADIUS:
            current_face_area = w * h
            if current_face_area > max_face_area:
                max_face_area = current_face_area
                best_face_bbox = (x, y, w, h)

    if best_face_bbox:
        (x, y, w, h) = best_face_bbox
        y1_roi, y2_roi = max(0, y), min(gray_frame.shape[0], y + h)
        x1_roi, x2_roi = max(0, x), min(gray_frame.shape[1], x + w)
        face_roi = gray_frame[y1_roi:y2_roi, x1_roi:x2_roi]

        if face_roi.size == 0:
            return False, None

        mean_brightness = np.mean(face_roi)
        if mean_brightness < 50 or mean_brightness > 200:
            return False, None

        laplacian_var = cv2.Laplacian(face_roi, cv2.CV_64F).var()
        if laplacian_var < 100:
            return False, None

        return True, best_face_bbox

    return False, None


def load_known_embeddings():
    print("Pre-loading is handled by S3 sync function.")
    known_embeddings.clear()


def admin_login():
    if not ADMIN_PASSWORD:
        messagebox.showerror(
            "Configuration Error",
            "ADMIN_PASSWORD is not set in environment variables."
        )
        return

    password = simpledialog.askstring("Admin Login", "Enter Admin Password:", show="*")
    if password == ADMIN_PASSWORD:
        name = simpledialog.askstring("New Employee", "Enter Employee Name:")
        if not name:
            return

        local_folder_path = os.path.join(DATASET_PATH, name)
        os.makedirs(local_folder_path, exist_ok=True)

        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            messagebox.showerror("Camera Error", "Could not open camera. Please check if it's in use.")
            return

        count = 0
        print(f"Starting face capture for {name}")

        capture_instructions = [
            "Look straight at the camera",
            "Slightly turn your head left",
            "Slightly turn your head right",
            "Look up slightly",
            "Look down slightly",
            "Smile naturally",
        ]

        current_instruction_idx = 0
        captured_local_files = []

        while count < len(capture_instructions):
            ret, frame = cap.read()
            if not ret:
                print("Failed to get frame from camera for capture.")
                break

            overlay = frame.copy()
            cv2.circle(overlay, CIRCLE_CENTER, CIRCLE_RADIUS, (0, 255, 255), 2)

            face_detected, face_bbox = check_face_in_circle(frame)

            color = (0, 0, 255)
            instruction_text = (
                f"Position face in circle ({count+1}/{len(capture_instructions)}): "
                f"{capture_instructions[current_instruction_idx]}"
            )

            if face_detected and face_bbox:
                color = (0, 255, 0)
                instruction_text = (
                    f"Good! Press 'C' to capture ({count+1}/{len(capture_instructions)}): "
                    f"{capture_instructions[current_instruction_idx]}"
                )
                (x, y, w, h) = face_bbox
                cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)

            cv2.putText(overlay, instruction_text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.imshow("Capture Face", overlay)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("c") and face_detected and face_bbox:
                (x, y, w, h) = face_bbox
                y1, y2 = max(0, y), min(frame.shape[0], y + h)
                x1, x2 = max(0, x), min(frame.shape[1], x + w)
                face_crop = frame[y1:y2, x1:x2]

                if face_crop.size == 0:
                    print("Error: Cropped face region is empty. Skipping capture.")
                    continue

                local_filename = os.path.join(local_folder_path, f"{name}_{count+1}.jpg")

                success = cv2.imwrite(local_filename, face_crop)
                if success:
                    print(f"Captured image {count+1} locally: {local_filename}")
                    captured_local_files.append(local_filename)
                    count += 1
                    current_instruction_idx = min(count, len(capture_instructions) - 1)
                else:
                    print(f"Failed to save image {count+1} locally.")
            elif key == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

        if count > 0:
            messagebox.showinfo("Success", f"Captured {count} pictures locally. Now uploading to S3...")

            all_uploaded_successfully = True
            for local_file_path in captured_local_files:
                s3_object_key = os.path.join(name, os.path.basename(local_file_path)).replace("\\", "/")
                if not upload_file_to_s3(local_file_path, s3_object_key):
                    all_uploaded_successfully = False
                    break

            if all_uploaded_successfully:
                messagebox.showinfo("S3 Upload Success", "All pictures uploaded to S3. Syncing cache...")
                sync_s3_to_local_cache()
            else:
                messagebox.showerror("S3 Upload Failed", "Some images failed to upload to S3. Check console for errors.")
        else:
            messagebox.showwarning("Warning", "No pictures were captured.")
    else:
        messagebox.showerror("Error", "Invalid Password")


def start_attendance():
    sync_s3_to_local_cache()

    if not os.path.exists(DATASET_PATH) or not os.listdir(DATASET_PATH):
        messagebox.showwarning("No Data", "No employee face data found in local cache. Please check S3 or enroll employees.")
        return

    cooldown_tracker = {}
    cooldown_time = 10

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        messagebox.showerror("Camera Error", "Could not open camera. Please check if it's in use or try restarting.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    current_recognition_name = "Unknown"
    current_recognition_confidence_score = 0.0
    last_recognition_processing_time = time.time()

    print("Starting face recognition...")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to get frame from camera")
            time.sleep(0.1)
            continue

        overlay = frame.copy()
        cv2.circle(overlay, CIRCLE_CENTER, CIRCLE_RADIUS, (0, 255, 255), 2)

        face_detected_by_cascade, face_bbox = check_face_in_circle(frame)

        display_text = "Position face in circle"
        display_color = (0, 0, 255)

        if face_detected_by_cascade and face_bbox:
            (x, y, w, h) = face_bbox
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 255), 2)

            if time.time() - last_recognition_processing_time > 2.0:
                last_recognition_processing_time = time.time()
                try:
                    y1, y2 = max(0, y), min(frame.shape[0], y + h)
                    x1, x2 = max(0, x), min(frame.shape[1], x + w)
                    face_to_recognize = frame[y1:y2, x1:x2]

                    if face_to_recognize.size == 0:
                        current_recognition_name = "No Face Data"
                        current_recognition_confidence_score = 0.0
                        display_text = "No Recognizable Face"
                        display_color = (0, 165, 255)
                        continue

                    dfs = DeepFace.find(
                        img_path=face_to_recognize,
                        db_path=DATASET_PATH,
                        model_name="Facenet512",
                        enforce_detection=True,
                        detector_backend="retinaface",
                        distance_metric="euclidean_l2",
                        align=True,
                    )

                    if dfs and not dfs[0].empty:
                        best_match_row = dfs[0].iloc[0]
                        identity_path = best_match_row["identity"]
                        matched_name = os.path.basename(os.path.dirname(identity_path))
                        distance_found = best_match_row["distance"]

                        FACENET_L2_THRESHOLD = 0.8

                        if distance_found < FACENET_L2_THRESHOLD:
                            now = datetime.datetime.now().timestamp()
                            if matched_name not in cooldown_tracker or now - cooldown_tracker[matched_name] > cooldown_time:
                                present_employees.add(matched_name)
                                cooldown_tracker[matched_name] = now
                                if matched_name not in beeped_employees:
                                    try:
                                        if os.path.exists(DING_SOUND_PATH):
                                            pygame.mixer.music.load(DING_SOUND_PATH)
                                            pygame.mixer.music.play()
                                        beeped_employees.add(matched_name)
                                    except pygame.error as e:
                                        print(f"Error playing sound: {e}")

                            current_recognition_name = matched_name
                            current_recognition_confidence_score = max(
                                0, (1 - (distance_found / FACENET_L2_THRESHOLD))
                            ) * 100
                            display_text = f"{current_recognition_name} Present"
                            display_color = (0, 255, 0)
                        else:
                            current_recognition_name = "Unknown Person"
                            current_recognition_confidence_score = max(
                                0, (1 - (distance_found / FACENET_L2_THRESHOLD))
                            ) * 100
                            display_text = "Unknown Person"
                            display_color = (0, 165, 255)
                    else:
                        current_recognition_name = "No Match"
                        current_recognition_confidence_score = 0.0
                        display_text = "No Match Found"
                        display_color = (0, 165, 255)

                except ValueError as ve:
                    if "Face could not be detected" in str(ve):
                        current_recognition_name = "No Face Detected"
                        current_recognition_confidence_score = 0.0
                        display_color = (0, 0, 255)
                    else:
                        current_recognition_name = "Error Processing"
                        current_recognition_confidence_score = 0.0
                        display_color = (0, 0, 255)

                except Exception as e:
                    current_recognition_name = "Error Processing"
                    current_recognition_confidence_score = 0.0
                    display_color = (0, 0, 255)
                    print(f"General Recognition Error: {e}")

            else:
                if current_recognition_name in present_employees:
                    display_text = f"{current_recognition_name} Present"
                    display_color = (0, 255, 0)
                elif current_recognition_name == "Unknown Person":
                    display_text = "Unknown Person"
                    display_color = (0, 165, 255)
                elif current_recognition_name == "No Match":
                    display_text = "No Match Found"
                    display_color = (0, 165, 255)
                elif current_recognition_name == "No Face Detected":
                    display_text = "No Face Detected (DeepFace)"
                    display_color = (0, 0, 255)
                elif current_recognition_name == "Error Processing":
                    display_text = "Processing Error"
                    display_color = (0, 0, 255)
                else:
                    display_text = "Face Detected (Processing...)"
                    display_color = (255, 255, 0)
        else:
            current_recognition_name = "Unknown"
            current_recognition_confidence_score = 0.0
            display_text = "Position face in circle"
            display_color = (0, 0, 255)

        cv2.putText(overlay, display_text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, display_color, 2)
        if current_recognition_name not in ["Unknown", "Error Processing", "No Face Detected", "No Match"]:
            cv2.putText(
                overlay,
                f"Similarity: {current_recognition_confidence_score:.0f}%",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                display_color,
                2,
            )
        elif current_recognition_name == "Unknown Person":
            cv2.putText(
                overlay,
                f"Match Sim: {current_recognition_confidence_score:.0f}%",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                display_color,
                2,
            )

        cv2.putText(overlay, f"Today's Present: {len(present_employees)}", (30, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        current_time_str = datetime.datetime.now().strftime("%H:%M:%S")
        cv2.putText(overlay, current_time_str, (500, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 1)

        cv2.imshow("Face Recognition Attendance", overlay)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            present_employees.clear()
            cooldown_tracker.clear()
            beeped_employees.clear()
            print("Attendance reset for the day.")
            current_recognition_name = "Unknown"
            current_recognition_confidence_score = 0.0

    cap.release()
    cv2.destroyAllWindows()
    save_attendance()
    print(f"Attendance session ended. Total employees marked present: {len(present_employees)}")


root = Tk()
root.title("Face Recognition Attendance System")
root.geometry("380x300")

Button(root, text="Start Attendance", command=start_attendance, width=30, height=2, bg="green", fg="white").pack(pady=10)
Button(root, text="Admin Login (Add Employee)", command=admin_login, width=30, height=2, bg="blue", fg="white").pack(pady=10)
Button(root, text="Exit", command=root.destroy, width=30, height=2, bg="red", fg="white").pack(pady=10)

instructions = """Instructions:
• Ensure good lighting.
• Position face clearly within yellow circle.
• During capture, follow angle prompts.
• Press 'Q' to quit any camera view.
• Press 'R' to reset today's attendance.
• Set ADMIN_PASSWORD and AWS_S3_BUCKET_NAME in environment variables."""
Label(root, text=instructions, justify="left", font=("Arial", 9)).pack(pady=5)

root.mainloop()