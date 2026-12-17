import time
from pathlib import Path
import cv2
import mediapipe as mp
import ollama
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import FaceLandmarksConnections
from concurrent.futures import ThreadPoolExecutor

CAMERA_INDEX = 0
CAMERA_BACKEND = cv2.CAP_DSHOW
MAX_FAILED_READS = 30
MAX_RECONNECTS = 3
MODEL_PATH = Path(__file__).parent / "models" / "face_landmarker.task"
MAX_FACES = 5
CONTOUR_COLOR = (0,255,0)
IRIS_COLOR = (255,200,0)
POINT_COLOR = (0,0,255)
TEXT_BOX_COLOR = (0, 0, 0)

KEEP_ALIVE = "30m"
DRAW_MODES = ["none", "contours", "points"]

BOX_COLOR = (0, 255, 255)  
BOX_PADDING = 0.1  
CORNER_LENGTH = 0.25  
LABEL_TEXT_COLOR = (0, 0, 0)  
LABEL_FONT = cv2.FONT_HERSHEY_SIMPLEX
LABEL_SCALE = 0.6
DESCRIBE_INTERVAL = 2.0
TEXT_LINE_HEIGHT = 24

VISION_MODEL = "qwen3-vl:8b-instruct"
DESCRIBE_PROMPT = (
    "Describe this person's hair, glasses and clothing in one line each. "
    "If something is not visible, answer unknown."
)

OLLAMA_TIMEOUT = 120
ollama_client = ollama.Client(timeout=OLLAMA_TIMEOUT)



def load_vision_model():
    """ Load the model into the GPU memory. """
    ollama_client.chat(
        model=VISION_MODEL,
        messages=[{"role": "user", "content": "Reply with OK."}],
        think=False,
        options={"num_predict": 1},
        keep_alive=KEEP_ALIVE,
    )
    return None


def crop_box(frame, box):
    left, top, right, bottom = box
    return frame[top:bottom, left:right].copy()


def describe_image(image):
    """ Send an image to the vision model and return text answer. """
    ok, jpeg = cv2.imencode(".jpg", image)
    if not ok:
        return "Could not encode the image."

    response = ollama_client.chat(
        model=VISION_MODEL,
        messages=[{
            "role": "user",
            "content": DESCRIBE_PROMPT,
            "images": [jpeg.tobytes()],
        }],
        think=False,
        options={"temperature": 0},
        keep_alive=KEEP_ALIVE,
    )
    return response.message.content


def get_face_box(points, frame_shape):
    """ Return (left, top, right, bottom) around the face, with padding, inside the frame. """
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    left, right = min(xs), max(xs)
    top, bottom = min(ys), max(ys)

    pad_x = int((right - left) * BOX_PADDING)
    pad_y = int((bottom - top) * BOX_PADDING)

    height, width = frame_shape[:2]
    left = max(0, left - pad_x)
    right = min(width - 1, right + pad_x)
    top = max(0, top - pad_y)
    bottom = min(height - 1, bottom + pad_y)
    return left, top, right, bottom


def draw_corner_box(frame, box, color, thickness=2):
    """ Draw only the four corners of the box, for a HUD look. """
    left, top, right, bottom = box
    length = int(min(right - left, bottom - top) * CORNER_LENGTH)

    # Each corner
    corners = [
        ((left, top), (1, 1)),
        ((right, top), (-1, 1)),
        ((left, bottom), (1, -1)),
        ((right, bottom), (-1, -1)),
    ]
    for (x, y), (dx, dy) in corners:
        cv2.line(frame, (x, y), (x + dx * length, y), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x, y), (x, y + dy * length), color, thickness, cv2.LINE_AA)



def to_index_pairs(connections):
    """ Convert Mediapipe connection objects to simple (start, end) tuples. """
    return [(c.start, c.end) for c in connections]

CONTOUR_CONNECTIONS = to_index_pairs(FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS)
IRIS_CONNECTIONS = (
    to_index_pairs(FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS)
    + to_index_pairs(FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS)
)

def open_camera():
    camera = cv2.VideoCapture(CAMERA_INDEX, CAMERA_BACKEND)
    if not camera.isOpened():
        camera.release()
        return None
    return camera

def create_face_landmarker():
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=MAX_FACES,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.FaceLandmarker.create_from_options(options)


def draw_label(frame, box, text):
    """ Draw the text on a filled background just above the box. """
    left, top, _, _ = box
    (text_width, text_height), baseline = cv2.getTextSize(text, LABEL_FONT, LABEL_SCALE, 1)
    label_height = text_height + baseline + 8

    # Above the box, or inside it when there is no room at the top of the frame
    label_top = top - label_height
    if label_top < 0:
        label_top = top

    cv2.rectangle(frame, (left, label_top), (left + text_width + 8, label_top + label_height),
                  BOX_COLOR, -1)
    cv2.putText(frame, text, (left + 4, label_top + text_height + 4),
                LABEL_FONT, LABEL_SCALE, LABEL_TEXT_COLOR, 1, cv2.LINE_AA)



def to_pixels(frame, face_landmarks):
    """ Convert normalized landmark coordinates (0-1) to pixel coordinates. """
    height, width = frame.shape[:2]
    return [(int(lm.x * width), int(lm.y * height)) for lm in face_landmarks]

def draw_connections(frame, points, connections, color, thickness=1):
    for start, end in connections:
        cv2.line(frame, points[start], points[end], color, thickness, cv2.LINE_AA)

def draw_face(frame, points, mode):
    if mode == "mesh":
        draw_connections(frame, points, MESH_CONNECTIONS, MESH_COLOR)
        draw_connections(frame, points, CONTOUR_CONNECTIONS, CONTOUR_COLOR)
    elif mode == "contours":
        draw_connections(frame, points, CONTOUR_CONNECTIONS, CONTOUR_COLOR, 2)
    elif mode == "points":
        for point in points:
            cv2.circle(frame, point, 1, POINT_COLOR, -1)
    else:
        return

    draw_connections(frame, points, IRIS_CONNECTIONS, IRIS_COLOR, 2)


def draw_text(frame, text, position, color=(255, 255, 255), scale=0.6):
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 2, cv2.LINE_AA)

def draw_text_block(frame, lines, bottom_left):
    """ Draw several lines of text on a dark background. """
    x, bottom = bottom_left
    widths = [cv2.getTextSize(line, LABEL_FONT, LABEL_SCALE, 1)[0][0] for line in lines]
    top = bottom - TEXT_LINE_HEIGHT * len(lines) - 8

    cv2.rectangle(frame, (x, top), (x + max(widths, default=0) + 16, bottom),
                  TEXT_BOX_COLOR, -1)
    for index, line in enumerate(lines):
        y = top + TEXT_LINE_HEIGHT * (index + 1)
        cv2.putText(frame, line, (x + 8, y), LABEL_FONT, LABEL_SCALE,
                    (255, 255, 255), 1, cv2.LINE_AA)


def main():
    if not MODEL_PATH.exists():
        print(f"Model not found: {MODEL_PATH}")
        print("See the README for download instructions.")
        return
    
    executor = ThreadPoolExecutor(max_workers=1)
    pending = executor.submit(load_vision_model)

    request_start = time.time()
    last_request_time = 0.0
    last_latency = None
    description = "Loading the vision model..."
    auto_describe = True

    camera = open_camera()
    if camera is None:
        print("Could not open the webcam.")
        executor.shutdown(wait=False, cancel_futures=True)
        return

    landmarker = create_face_landmarker()
    start_time = time.time()
    previous_time = start_time
    failed_reads = 0
    reconnects = 0
    mode_index = 0

    
    # Main loop: one frame per iteration
    while True:
        ok, frame = camera.read()

        if not ok:
            failed_reads += 1
            if failed_reads < MAX_FAILED_READS:
                time.sleep(0.01)
                continue

            # Too many failures in arow
            if reconnects >= MAX_RECONNECTS:
                print("The webcam stopped responding. Exiting.")
                break

            reconnects += 1
            print(f"Webcam stopped responding, reconnecting ({reconnects}/{MAX_RECONNECTS})...")
            camera.release()
            time.sleep(1)
            camera = open_camera()
            if camera is None:
                print("Could not reopen the webcam. Exiting.")
                break
            failed_reads = 0
            continue

        # A frame was read successfully
        failed_reads = 0
        reconnects = 0

        # Mirror Effect
        frame = cv2.flip(frame, 1)

        # Detect face landmarks
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int((time.time() - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)


        # Compute the points and box of each face
        faces = []  
        for face_landmarks in result.face_landmarks:
            points = to_pixels(frame, face_landmarks)
            box = get_face_box(points, frame.shape)
            faces.append((box, points))
            
        # Number the faces from left to right
        faces.sort(key=lambda face: face[0][0])

        # Vision model, part 1
        if pending is not None and pending.done():
            try:
                answer = pending.result()
                if answer is None:
                    description = "Vision model ready."
                else:
                    description = answer
                    last_latency = time.time() - request_start
            except Exception as error:
                description = f"Vision model error: {error}"
            pending = None

        # Vision model, part 2.
        if (auto_describe and pending is None and faces
                and time.time() - last_request_time >= DESCRIBE_INTERVAL):
            box, _ = faces[0]
            face_image = crop_box(frame, box) 
            pending = executor.submit(describe_image, face_image)
            request_start = last_request_time = time.time()

        # Draw each face
        mode = DRAW_MODES[mode_index]
        for number, (box, points) in enumerate(faces, start=1):
            draw_face(frame, points, mode)
            draw_corner_box(frame, box, BOX_COLOR)
            draw_label(frame, box, f"Face {number}")

        # Draw the description and the vision model status
        if pending is not None:
            elapsed = time.time() - request_start
            status = f"Vision model: working... {elapsed:.0f} s"
        elif last_latency is not None:
            status = f"Vision model: {last_latency:.2f} s"
        else:
            status = "Vision model: idle"
        if not auto_describe:
            status += " (paused, d to resume)"
        lines = [status] + [line for line in description.splitlines() if line.strip()]
        height = frame.shape[0]
        draw_text_block(frame, lines, (10, height - 10))

        # Compute FPS and show the status
        now = time.time()
        fps = 1 / max(now - previous_time, 1e-6)
        previous_time = now
        draw_text(frame, f"FPS: {fps:.0f}", (10, 30), (0, 255, 0), 0.8)
        draw_text(frame, f"Faces: {len(result.face_landmarks)}", (10, 60))
        draw_text(frame, f"Mode: {mode} (m to change)", (10, 90))


        # Show the frame and handle keys
        cv2.imshow("Face Analysis", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("m"):
            mode_index = (mode_index + 1) % len(DRAW_MODES)
        if key == ord("d"):
            auto_describe = not auto_describe


    # Release ressources
    executor.shutdown(wait=False, cancel_futures=True)
    landmarker.close()
    if camera is not None:
        camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
