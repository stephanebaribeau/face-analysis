Face Analysis

Real-time face analysis from a webcam, built with Python, MediaPipe and OpenCV.

The program detects the face, draws its landmark mesh, reads facial expressions, and estimates attributes such as age, apparent gender and skin tone.

Goals
Detect a face and display its 478 landmarks
Read facial expressions (smile, blink, raised eyebrows) from blendshape scores
Estimate age as a range, smoothed over time
Estimate apparent gender with a confidence score
Measure skin tone and map it to the Monk Skin Tone scale, with lighting correction
Compare results under different lighting conditions to observe model bias
Progress
Step	Description	Status
1	Project and environment setup	Done
2	Detect the face and draw the landmark mesh	To do
3	Facial expressions with blendshapes	To do
4	Age estimation (range + smoothing)	To do
5	Apparent gender estimation (with confidence)	To do
6	Skin tone measurement (Monk scale, lighting correction)	To do
7	Lighting and bias comparison	To do
A note on estimates

Age, apparent gender and skin tone are estimates, not facts. Age models are commonly off by 5 to 10 years, gender models only guess appearance and are known to be less accurate for some groups of people, and skin tone readings change a lot with lighting. The app shows these values as estimates with a confidence level.

The app processes frames live and does not save any face image. If you record other people, ask for their consent first: face data is biometric data and is protected by privacy laws in many places.

Requirements
Windows, macOS or Linux
Python 3.9 to 3.14 (MediaPipe does not support Python 3.15 yet)
A webcam
Installation
1. Clone the repository
bash
git clone https://github.com/stephanebaribeau/face-analysis
cd face-analysis
2. Create and activate a virtual environment

Windows (PowerShell):

powershell
py -3.14 -m venv .venv
.venv\Scripts\activate

If PowerShell blocks the activation script, run Set-ExecutionPolicy -Scope CurrentUser RemoteSigned once, then try again.

macOS / Linux:

bash
python3.14 -m venv .venv
source .venv/bin/activate
3. Install dependencies
bash
python -m pip install --upgrade pip
pip install -r requirements.txt

MediaPipe installs its own OpenCV build (opencv-contrib-python). Do not install opencv-python on top of it: both packages provide the cv2 module and will conflict.

4. Download the face landmark model

The model is not tracked in Git. Download it into the models/ folder.

Windows:

powershell
curl.exe -L --create-dirs -o models/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task

macOS / Linux:

bash
curl -L --create-dirs -o models/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
5. Check the installation
bash
python -c "import sys, mediapipe as mp, cv2; print(sys.executable); print('MediaPipe', mp.__version__, '| OpenCV', cv2.__version__)"

The printed path should point to the project's .venv folder.

Usage
bash
python main.py

Press q to quit (the video window must have focus).

### 5. Install Ollama and the vision model

The face description uses a local vision model through [Ollama](https://ollama.com).

1. Download and install Ollama for your system.
2. Pull the vision model (about 6 GB):

   ```bash
   ollama pull qwen3-vl:8b-instruct
   ```

A GPU with at least 8 GB of VRAM is recommended. To use another vision model, change `VISION_MODEL` in `main.py`.


Project structure
face-analysis/
├── data/                      # Measurements and logs (not tracked)
├── models/
│   └── face_landmarker.task   # MediaPipe model (downloaded, not tracked)
├── .gitignore
├── main.py                    # Main program
├── README.md
└── requirements.txt
Troubleshooting
Problem	Fix
pip install mediapipe fails	Check python --version. You need Python 3.9 to 3.14.
Could not enumerate video devices	No camera found. Make sure it is plugged in and works in the Windows Camera app.
"Could not open the webcam"	Close other apps using the camera (Teams, Zoom, etc.) or try CAMERA_INDEX = 1.
Python cannot access the camera	Settings > Privacy & security > Camera > enable "Let desktop apps access your camera".
Webcam stops after a while	Disable USB power saving in Device Manager, or try another USB port.
Wrong Python interpreter	Make sure (.venv) shows in the terminal prompt, otherwise activate the environment again.
Resources
MediaPipe Face Landmarker
MediaPipe setup guide for Python
Monk Skin Tone Scale
OpenCV documentation