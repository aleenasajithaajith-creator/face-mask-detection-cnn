# Face Mask Detection using CNN and OpenCV

This project trains a Convolutional Neural Network (CNN) in TensorFlow/Keras to classify faces as wearing a mask or not, and uses OpenCV with a Haar Cascade classifier to detect faces and show live predictions from a webcam or an image.

## Project Files

- `Mask_Detection_CNN.ipynb` - Jupyter/Colab notebook covering dataset loading, preprocessing, CNN model training, evaluation, and saving the trained model.
- `mask_detection_cam.py` - Python script using OpenCV to detect faces and classify them with the saved Keras model.
- `Resources/mask_detection_cnn.keras` - Trained CNN model weights (stored using Git LFS).
- `Resources/haarcascade_frontalface_default.xml` - OpenCV Haar Cascade file for frontal face detection.
- `requirements.txt` - Required Python packages.

## Dataset and Preprocessing

The model was trained on 1,376 images split across two classes:
- `with_mask` (690 images)
- `without_mask` (686 images)

All images were converted to RGB, resized to `100 x 100`, normalized to `[0, 1]`, and split into 80% training (1,100 images) and 20% testing (276 images).

## Model Results

- Test accuracy: **96.01%** on 276 test images.

## How to Run Locally

1. Clone the repository (make sure Git LFS is installed so the `.keras` model downloads properly):
   ```bash
   git lfs install
   git clone https://github.com/aleenasajithaajith-creator/face-mask-detection-cnn.git
   cd face-mask-detection-cnn
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run webcam detection:
   ```bash
   python mask_detection_cam.py
   ```
   Or test on a single image:
   ```bash
   python mask_detection_cam.py --image path/to/image.jpg
   ```
