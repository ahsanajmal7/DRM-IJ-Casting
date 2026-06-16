## Automatic Image Renaming using Face Recognition

This project automatically detects known people in images and renames files based on recognized faces. It uses local face recognition (no external APIs), OpenCV, and the `face_recognition` library.

### Folder Structure

```
project/
  known_faces/
  unknown_images/
  output/
  logs/
  main.py
  utils.py
  requirements.txt
  README.md
```

- `known_faces/`: Subfolders per person. Each subfolder name is the person/character name and contains 2–5 clear images.
- `unknown_images/`: Images to process (e.g., `IMG_1234.jpg`).
- `output/`: Renamed images are saved here (originals are left untouched).
- `logs/`: Contains `logs.txt` with processing logs.

### Installation

1) Create and activate a virtual environment (recommended).

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# macOS/Linux
source .venv/bin/activate
```

2) Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Notes:
- `face_recognition` depends on `dlib` and `cmake`. If installation fails, ensure you have build tools installed on your system. On Windows, install Build Tools for Visual Studio; on macOS, install Xcode command line tools; on Linux, install `build-essential`, `cmake`, and `libopenblas-dev`/`liblapack-dev`.

### Usage

Place your data:
- Put reference images in `known_faces/<Name>/*.jpg`.
- Put images to rename in `unknown_images/*.jpg`.

Run:

```bash
python main.py --input unknown_images --output output --tolerance 0.55
```

Optional:
- `--known`: Path to the known faces directory (default: `known_faces`).
- `--model`: Face detection model (`hog` or `cnn`, default: `hog`). `cnn` is more accurate but needs a GPU or is slower on CPU.

### Behavior

- Face encodings are created from all images in `known_faces/`.
- Each image in `--input` is scanned:
  - If no face is detected: The image is renamed to `Unknown_<idx>.<ext>`.
  - If one face is detected and matches: `Name_<idx>.<ext>`.
  - If multiple faces are detected:
    - If multiple recognizable people: `Group_Name1_Name2_..._<idx>.<ext>`.
    - Otherwise, if only one recognizable face: use that name.
    - If no recognizable faces: `Unknown_<idx>.<ext>`.
- Safe renaming: the tool avoids overwriting by finding the next available index.
- Logs are written to `logs/logs.txt` with: `original -> new -> detected_names`.
- Progress is shown via a progress bar.

### Examples

```bash
# Default layout
python main.py --input unknown_images --output output --tolerance 0.6

# Custom known faces folder and using CNN detector
python main.py --known data/characters --input data/raw --output data/renamed --tolerance 0.5 --model cnn
```

### Troubleshooting

- If you see "No module named face_recognition": ensure the virtual environment is activated and `pip install -r requirements.txt` completed successfully.
- If images are skipped as corrupted: verify they can be opened with an image viewer; re-export/fix the files.
- Recognition quality depends on reference images being clear, frontal, and well-lit.

### License

MIT

