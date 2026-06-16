import os
from typing import Dict, List, Optional, Tuple

import cv2
import face_recognition
import numpy as np


def ensure_directory(path: str) -> None:
	"""
	Create directory path if it does not exist.
	"""
	os.makedirs(path, exist_ok=True)


def list_image_files(directory: str) -> List[str]:
	"""
	List image files in a directory. Supports common extensions.
	"""
	valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
	paths: List[str] = []
	for entry in os.scandir(directory):
		if not entry.is_file():
			continue
		ext = os.path.splitext(entry.name)[1].lower()
		if ext in valid_exts:
			paths.append(entry.path)
	return sorted(paths)


def load_known_faces(known_dir: str) -> Dict[str, List[np.ndarray]]:
	"""
	Load and group images of known faces from subfolders named by person.
	Returns a map: person_name -> list[image_array (RGB)].
	"""
	name_to_images: Dict[str, List[np.ndarray]] = {}
	if not os.path.isdir(known_dir):
		return name_to_images

	for entry in os.scandir(known_dir):
		if not entry.is_dir():
			continue
		person_name = entry.name.strip()
		if not person_name:
			continue
		image_paths = list_image_files(entry.path)
		images: List[np.ndarray] = []
		for img_path in image_paths:
			try:
				image = face_recognition.load_image_file(img_path)  # RGB
				images.append(image)
			except Exception:
				# Skip unreadable/corrupted files
				continue
		if images:
			name_to_images[person_name] = images
	return name_to_images


def encode_faces(name_to_images: Dict[str, List[np.ndarray]]) -> Tuple[List[np.ndarray], List[str]]:
	"""
	Compute face encodings for all known images.
	Returns two parallel lists: encodings, names.
	If an image has multiple faces, the first encoding is used.
	"""
	encodings: List[np.ndarray] = []
	names: List[str] = []

	for name, images in name_to_images.items():
		for image in images:
			try:
				face_locations = face_recognition.face_locations(image, model="hog")
				if not face_locations:
					# No face in this reference image; skip
					continue
				face_encs = face_recognition.face_encodings(image, known_face_locations=face_locations)
				if not face_encs:
					continue
				encodings.append(face_encs[0])
				names.append(name)
			except Exception:
				# Skip problematic image
				continue
	return encodings, names


def determine_image_label(
	face_encodings: List[np.ndarray],
	known_encodings: List[np.ndarray],
	known_names: List[str],
	tolerance: float,
) -> List[str]:
	"""
	Given detected face encodings in one image, determine a list of recognized names.
	Uses distance to pick the best match for each detected face, subject to tolerance.
	Returns unique recognized names in the order they are first seen.
	"""
	recognized_ordered: List[str] = []
	seen = set()

	for enc in face_encodings:
		if not known_encodings:
			break
		try:
			distances = face_recognition.face_distance(known_encodings, enc)
			best_idx = int(np.argmin(distances))
			if distances[best_idx] <= tolerance:
				name = known_names[best_idx]
				if name not in seen:
					recognized_ordered.append(name)
					seen.add(name)
		except Exception:
			continue

	return recognized_ordered


def same_file_path(a: str, b: str) -> bool:
	return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def safe_rename_path(
	output_dir: str,
	base_name: str,
	ext: str,
	used_names: Dict[str, int],
	reserved_source_path: Optional[str] = None,
) -> str:
	"""
	Generate a safe, unique file path in output_dir with base_name and ext.

	Uses ``Name.jpg`` for the first file, then ``Name (2).jpg``, ``Name (3).jpg``, …
	(no ``Name_1`` / ``Name_2`` suffix). ``used_names`` stores the last assigned
	disambiguation index (1 = bare name, 2 = ``(2)``, etc.).

	If reserved_source_path is set (same-folder rename), a path that points at that
	file is treated as available so the name does not skip past the current file.
	"""
	ensure_directory(output_dir)
	attempt = used_names.get(base_name, 0) + 1
	while attempt < 1_000_000:
		if attempt == 1:
			filename = f"{base_name}{ext}"
		else:
			filename = f"{base_name} ({attempt}){ext}"
		full = os.path.join(output_dir, filename)
		available = (not os.path.exists(full)) or (
			reserved_source_path is not None and same_file_path(full, reserved_source_path)
		)
		if available:
			used_names[base_name] = attempt
			return full
		attempt += 1
	raise RuntimeError(f"Could not find an unused filename for {base_name!r} in {output_dir!r}")


def read_image_bgr(path: str):
	"""
	Read an image with OpenCV in BGR format.
	Returns None if the image cannot be read.
	"""
	try:
		return cv2.imread(path, cv2.IMREAD_COLOR)
	except Exception:
		return None


def bgr_to_rgb(image_bgr):
	"""
	Convert a BGR OpenCV image to RGB.
	"""
	return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

