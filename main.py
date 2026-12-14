import time
from pathlib import Path
from tkinter import image_names
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import FaceLandmarksConnections

CAMERA_INDEX = 0
CAMERA_BACKEND = cv2.CAP_DSHOW
MAX_FAILED_READS = 30
MAX_RECONNECTS = 3
MODEL_PATH = Path(__file__).parent / "models" / "face_landmarker.task"
MESH_COLOR = (180,180,180)
CONTOUR_COLOR = (0,255,0)
IRIS_COLOR = (255,200,0)
POINT_COLOR = (0,0,255)

DRAW_MODES = ["mesh", "contours", "points"]

def to_index_pairs(connections):
    """ Convert Mediapipe connection objects to simple (start, end) tuples. """
    return [(c.start, c.end) for c in connections]

MESH_CONNECTIONS = to_index_pairs(FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION)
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
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.FaceLandmarker.create_from_options(options)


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

    draw_connections(frame, points, IRIS_CONNECTIONS, IRIS_COLOR, 2)


def draw_text(frame, text, position, color=(255, 255, 255), scale=0.6):
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 2, cv2.LINE_AA)

def main():
    if not MODEL_PATH.exists():
        print(f"Model not found: {MODEL_PATH}")
        print("See the README to download instructions.")
        return
    
    # Open the webcam
    camera = open_camera()
    if camera is None:
        print("Count not open the webcam.")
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
            print(f"Webcam stopped responding, reconnecting({reconnects}/{MAX_RECONNECTS})...")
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


        # Draw each face
        mode = DRAW_MODES[mode_index]
        for face_landmarks in result.face_landmarks:
            points = to_pixels(frame, face_landmarks)
            draw_face(frame, points, mode)


        # Compute FPS and show the status
        now = time.time()
        fps = 1 / max(now-previous_time, 1e-6)
        previous_time = now
        draw_text(frame, f"FPS: {fps:.0f}", (10,30), (0,255,0), 0.8)
        draw_text(frame, f"Faces: {len(result.face_landmarks)}", (10,60))
        draw_text(frame, f"Mode: {mode} (m to change)", (10,90))


        # Show the frame and handle keys
        cv2.imshow("Face Analysis", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("m"):
            mode_index = (mode_index + 1) % len(DRAW_MODES)


    # Release ressources
    landmarker.close()
    if camera is not None:
        camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
