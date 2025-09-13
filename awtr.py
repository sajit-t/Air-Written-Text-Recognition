from flask import Flask, render_template, Response
import cv2
import mediapipe as mp
import numpy as np
import threading

app = Flask(__name__)

# ===== Threaded video capture class =====
class VideoCaptureAsync:
    def __init__(self, src=0, width=640, height=480):
        self.cap = self.get_working_camera(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.ret, self.frame = self.cap.read()
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self.update, daemon=True).start()

    def get_working_camera(self, max_cameras=5):
        for i in range(max_cameras):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                print(f"Using camera index {i}")
                return cap
            cap.release()
        raise Exception("No working camera found")

    def update(self):
        while self.running:
            ret, frame = self.cap.read()
            with self.lock:
                self.ret, self.frame = ret, frame

    def read(self):
        with self.lock:
            return self.ret, self.frame.copy() if self.ret else None

    def release(self):
        self.running = False
        self.cap.release()

# ===== Initialize camera =====
cap = VideoCaptureAsync()

# ===== MediaPipe setup =====
mpHands = mp.solutions.hands
hands = mpHands.Hands(model_complexity=0, max_num_hands=1)
mpDraw = mp.solutions.drawing_utils

# ===== Canvas setup =====
canvas = np.ones((480, 640, 3), dtype=np.uint8) * 255
prev_x, prev_y = None, None

# ===== Frame generator =====
def generate_frames(feed="webcam"):
    global canvas, prev_x, prev_y
    frame_count = 0
    while True:
        frame_count += 1
        success, frame = cap.read()
        if not success or frame is None:
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        display = canvas.copy() if feed == "canvas" else frame.copy()

        if result.multi_hand_landmarks:
            for handLms in result.multi_hand_landmarks:
                lmList = [(int(lm.x*frame.shape[1]), int(lm.y*frame.shape[0])) for lm in handLms.landmark]

                if lmList:
                    x_tip, y_tip = lmList[8]
                    x_pip, y_pip = lmList[6]

                    # Draw only if index finger is up
                    if y_tip < y_pip:
                        if prev_x is not None and prev_y is not None:
                            cv2.line(canvas, (prev_x, prev_y), (x_tip, y_tip), (0,0,0), 4)
                            cv2.line(display, (prev_x, prev_y), (x_tip, y_tip), (255,0,0), 4)
                        prev_x, prev_y = x_tip, y_tip
                    else:
                        prev_x, prev_y = None, None

                mpDraw.draw_landmarks(display, handLms, mpHands.HAND_CONNECTIONS)

        # Lower JPEG quality for faster streaming
        _, buffer = cv2.imencode('.jpg', display, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ===== Flask routes =====
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed/<feed>')
def video_feed(feed):
    return Response(generate_frames(feed),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/clear_canvas')
def clear_canvas():
    global canvas, prev_x, prev_y
    canvas = np.ones((480, 640, 3), dtype=np.uint8) * 255
    prev_x, prev_y = None, None
    return "Canvas Cleared"

# ===== Cleanup on exit =====
import atexit
atexit.register(lambda: cap.release())

# ===== Run Flask =====
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
