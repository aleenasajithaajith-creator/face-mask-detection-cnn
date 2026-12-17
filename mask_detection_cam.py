import argparse
import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "Resources", "mask_detection_cnn.keras")
CASCADE_PATH = os.path.join(BASE_DIR, "Resources", "haarcascade_frontalface_default.xml")

LABELS = {0: "With Mask", 1: "Without Mask"}
COLORS = {0: (0, 200, 0), 1: (0, 0, 255)}
IMG_SIZE = 100


def preprocess_face(face_bgr):
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, (IMG_SIZE, IMG_SIZE))
    face_norm = face_resized.astype(np.float32) / 255.0
    return np.expand_dims(face_norm, axis=0)


def detect_and_predict(frame, face_cascade, model):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(40, 40))

    predictions = []
    for (x, y, w, h) in faces:
        face_crop = frame[y:y + h, x:x + w]
        if face_crop.size == 0:
            continue

        batch = preprocess_face(face_crop)
        probs = model.predict(batch, verbose=0)[0]
        label_idx = int(np.argmax(probs))
        confidence = float(probs[label_idx]) * 100.0

        label_text = f"{LABELS[label_idx]} ({confidence:.1f}%)"
        color = COLORS[label_idx]

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.rectangle(frame, (x, max(0, y - 32)), (x + w, y), color, -1)
        cv2.putText(
            frame,
            label_text,
            (x + 6, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
        predictions.append((LABELS[label_idx], confidence))

    return frame, predictions


def run_on_image(image_path, face_cascade, model, show_window=True):
    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    annotated, predictions = detect_and_predict(frame, face_cascade, model)
    print(f"Faces detected: {len(predictions)}")
    for idx, (label, conf) in enumerate(predictions, start=1):
        print(f"Face {idx}: {label} ({conf:.2f}%)")

    if show_window:
        cv2.imshow("Mask Detection", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_webcam(face_cascade, model, camera_index=0):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    print("Press 'Esc' or 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        annotated, _ = detect_and_predict(frame, face_cascade, model)
        cv2.imshow("Mask Detection", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Face Mask Detection using CNN and OpenCV")
    parser.add_argument("--image", type=str, default=None, help="Optional path to an image file")
    parser.add_argument("--no-display", action="store_true", help="Run image inference without opening a window")
    args = parser.parse_args()

    model = load_model(MODEL_PATH)
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if face_cascade.empty():
        raise RuntimeError(f"Could not load Haar cascade from: {CASCADE_PATH}")

    if args.image:
        run_on_image(args.image, face_cascade, model, show_window=not args.no_display)
    else:
        run_webcam(face_cascade, model)


if __name__ == "__main__":
    main()
