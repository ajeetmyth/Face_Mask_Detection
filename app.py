import os
import cv2
import time
import threading
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, Response, jsonify
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['CAPTURE_FOLDER'] = 'static/captured'

# Ensure folders exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['CAPTURE_FOLDER'], exist_ok=True)

# Load model and cascade
model = load_model('mask_detector_cnn.h5')
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Video camera management
class VideoCamera:
    def __init__(self):
        self.cap = None
        self.lock = threading.Lock()
        self.last_frame = None

    def start(self):
        with self.lock:
            if self.cap is None or not self.cap.isOpened():
                self.cap = cv2.VideoCapture(0)
                time.sleep(0.5)

    def read(self):
        with self.lock:
            if self.cap is None or not self.cap.isOpened():
                return False, None
            ret, frame = self.cap.read()
            if ret:
                self.last_frame = frame.copy()
            return ret, frame

    def stop(self):
        with self.lock:
            if self.cap:
                self.cap.release()
                self.cap = None

camera = VideoCamera()

# Preprocess and predict
def preprocess_face(face_img):
    face_img = cv2.resize(face_img, (100, 100))
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_img = face_img.astype('float32') / 255.0
    face_img = np.expand_dims(face_img, axis=0)
    return face_img

def predict_label(face_img):
    processed = preprocess_face(face_img)
    prediction = model.predict(processed)[0]
    return "Mask" if prediction[0] < 0.5 else "No Mask"

def gen_frames():
    while True:
        ret, frame = camera.read()
        if not ret:
            time.sleep(0.1)
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]
            label = predict_label(face)
            color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        ret2, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# Routes
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_image():
    if 'image' not in request.files or request.files['image'].filename == '':
        return redirect(url_for('home'))

    file = request.files['image']
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    image = cv2.imread(filepath)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    result = "No Face Detected"
    for (x, y, w, h) in faces:
        face = image[y:y+h, x:x+w]
        result = predict_label(face)
        break

    return render_template('index.html', result=result, image_path=filepath)

@app.route('/webcam')
def webcam_page():
    return render_template('webcam.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_video', methods=['POST'])
def start_video():
    camera.start()
    return jsonify({"success": True})

@app.route('/stop_video', methods=['POST'])
def stop_video():
    camera.stop()
    return jsonify({"success": True})

@app.route('/capture', methods=['POST'])
def capture():
    if camera.last_frame is None:
        return jsonify({"success": False, "message": "No frame available"})

    frame = camera.last_frame
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    label = "No Face Detected"
    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        label = predict_label(face)
        break

    filename = f"capture_{int(time.time())}.jpg"
    filepath = os.path.join(app.config['CAPTURE_FOLDER'], filename)
    cv2.imwrite(filepath, frame)

    return jsonify({"success": True, "label": label, "image_path": filepath})

if __name__ == '__main__':
    app.run(debug=True)
