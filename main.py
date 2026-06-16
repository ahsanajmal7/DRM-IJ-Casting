import argparse
import os
import sys
import tkinter as tk
from tkinter import filedialog
from typing import Dict, List, Optional

import cv2
import face_recognition
from tqdm import tqdm

from utils import (
	ensure_directory,
	list_image_files,
	load_known_faces,
	encode_faces,
	determine_image_label,
	safe_rename_path,
	read_image_bgr,
	bgr_to_rgb,
	same_file_path,
)


def write_renamed_image(image_bgr, src_path: str, dst_path: str, *, in_source_dir: bool) -> bool:
	"""
	Save image to dst_path. If in_source_dir and dst differs from src, remove src so the
	original file is not left next to the renamed one (no duplicate).
	"""
	if same_file_path(src_path, dst_path):
		return bool(cv2.imwrite(dst_path, image_bgr))

	if not in_source_dir:
		return bool(cv2.imwrite(dst_path, image_bgr))

	dirname = os.path.dirname(dst_path)
	ext = os.path.splitext(dst_path)[1] or ".jpg"
	tmp_name = f".rename_tmp_{os.urandom(8).hex()}{ext}"
	tmp_path = os.path.join(dirname, tmp_name)
	try:
		if not cv2.imwrite(tmp_path, image_bgr):
			return False
		os.replace(tmp_path, dst_path)
	except OSError:
		try:
			if os.path.isfile(tmp_path):
				os.remove(tmp_path)
		except OSError:
			pass
		return False
	try:
		if os.path.isfile(src_path):
			os.remove(src_path)
	except OSError:
		pass
	return True


def write_log(log_path: str, original: str, new_name: str, detected: str) -> None:
	"""
	Append a single log line to the log file.
	"""
	with open(log_path, "a", encoding="utf-8") as f:
		f.write(f"{original} -> {new_name} -> {detected}\n")


def process_images(
	known_dir: str,
	input_dir: str,
	output_dir: str,
	logs_dir: str,
	tolerance: float = 0.55,
	model: str = "hog",
) -> None:
	"""
	Full processing pipeline:
	- load and encode known faces
	- iterate unknown images, detect/match faces
	- generate safe names and save copies to output
	- log results

	When input_dir and output_dir are the same folder, files are renamed in place: the
	original file is removed after the new name is written (no duplicate left behind).
	"""
	in_source_dir = os.path.normcase(os.path.normpath(input_dir)) == os.path.normcase(
		os.path.normpath(output_dir)
	)
	ensure_directory(output_dir)
	ensure_directory(logs_dir)
	log_path = os.path.join(logs_dir, "logs.txt")

	print("Loading known faces...")
	name_to_images = load_known_faces(known_dir)
	known_encodings, known_names = encode_faces(name_to_images)
	if not known_encodings:
		print("Warning: No known face encodings were created. All images may be labeled as Unknown.")

	unknown_images = list_image_files(input_dir)
	if not unknown_images:
		print("No images found to process.")
		return

	used_names: Dict[str, int] = {}

	for img_path in tqdm(unknown_images, desc="Processing images", unit="img"):
		original_filename = os.path.basename(img_path)
		ext = os.path.splitext(original_filename)[1].lower() or ".jpg"

		# Read with OpenCV for saving later
		image_bgr = read_image_bgr(img_path)
		if image_bgr is None:
			# corrupted or unreadable; skip
			write_log(log_path, original_filename, "SKIPPED", "Corrupted/Unreadable")
			continue

		# Convert to RGB for face_recognition
		image_rgb = bgr_to_rgb(image_bgr)

		try:
			locations = face_recognition.face_locations(image_rgb, model=model)
			if not locations:
				# No faces detected
				base = "Unknown"
				reserved = img_path if in_source_dir else None
				new_path = safe_rename_path(output_dir, base, ext, used_names, reserved_source_path=reserved)
				if not write_renamed_image(image_bgr, img_path, new_path, in_source_dir=in_source_dir):
					write_log(log_path, original_filename, "SKIPPED", "Failed to save output")
					continue
				write_log(log_path, original_filename, os.path.basename(new_path), "No face detected")
				continue

			encs = face_recognition.face_encodings(image_rgb, known_face_locations=locations)
			names_in_image: List[str] = determine_image_label(encs, known_encodings, known_names, tolerance)

			if len(names_in_image) == 0:
				base = "Unknown"
				detected_str = "Unknown"
			elif len(names_in_image) == 1:
				base = names_in_image[0]
				detected_str = base
			else:
				# Group image
				group_names = "_".join(sorted(names_in_image))
				base = f"Group_{group_names}"
				detected_str = ",".join(names_in_image)

			reserved = img_path if in_source_dir else None
			new_path = safe_rename_path(output_dir, base, ext, used_names, reserved_source_path=reserved)
			if not write_renamed_image(image_bgr, img_path, new_path, in_source_dir=in_source_dir):
				write_log(log_path, original_filename, "SKIPPED", "Failed to save output")
				continue
			write_log(log_path, original_filename, os.path.basename(new_path), detected_str)

		except Exception as e:
			# Any unexpected error per image should not stop the batch
			write_log(log_path, original_filename, "SKIPPED", f"Error: {e}")
			continue


def pick_directory(title: str) -> Optional[str]:
	"""Native folder picker; returns absolute path or None if cancelled."""
	root = tk.Tk()
	root.withdraw()
	root.attributes("-topmost", True)
	try:
		path = filedialog.askdirectory(title=title)
	finally:
		root.destroy()
	if not path:
		return None
	return os.path.normpath(path)


def build_arg_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Automatic image renaming using face recognition.")
	parser.add_argument("--known", type=str, default="known_faces", help="Path to known faces directory.")
	parser.add_argument(
		"--input",
		type=str,
		default=None,
		help="Folder of images to process. Omit if you use --pick-input.",
	)
	parser.add_argument(
		"--output",
		type=str,
		default=None,
		help="Where to save renamed images (any path, e.g. D:\\Results). Omit if you use --pick-output.",
	)
	parser.add_argument(
		"--pick-input",
		action="store_true",
		help="Choose the input images folder using a system dialog (use instead of typing --input).",
	)
	parser.add_argument(
		"--pick-output",
		action="store_true",
		help="Choose the output folder using a system dialog (use instead of typing --output).",
	)
	parser.add_argument(
		"--in-place",
		action="store_true",
		help="Rename images inside --input only; do not use a separate --output folder.",
	)
	parser.add_argument(
		"--pick-folder",
		action="store_true",
		help="Choose one folder; images are renamed there in place (same as --in-place --pick-input).",
	)
	parser.add_argument("--tolerance", type=float, default=0.55, help="Face match tolerance (lower is stricter).")
	parser.add_argument(
		"--model",
		type=str,
		default="hog",
		choices=["hog", "cnn"],
		help="Face detection model: 'hog' (fast, CPU) or 'cnn' (accurate, GPU/slow CPU).",
	)
	return parser


def main():
	parser = build_arg_parser()
	args = parser.parse_args()

	if args.pick_folder and (args.pick_input or args.pick_output):
		parser.error("Use either --pick-folder or --pick-input / --pick-output, not both.")
	if args.in_place and args.pick_output:
		parser.error("--in-place cannot be combined with --pick-output.")

	if args.pick_folder:
		chosen = pick_directory("Select folder to rename images in place")
		if not chosen:
			print("No folder selected.", file=sys.stderr)
			sys.exit(1)
		args.input = chosen
		args.output = chosen
		args.in_place = True

	if args.pick_input:
		chosen = pick_directory("Select folder with images to process")
		if not chosen:
			print("No input folder selected.", file=sys.stderr)
			sys.exit(1)
		args.input = chosen
	if args.pick_output:
		chosen = pick_directory("Select folder for renamed output images")
		if not chosen:
			print("No output folder selected.", file=sys.stderr)
			sys.exit(1)
		args.output = chosen

	if args.in_place:
		if not args.input:
			parser.error("--in-place requires --input (or --pick-input / --pick-folder).")
		if args.output and not same_file_path(args.input, args.output):
			parser.error("--in-place cannot be combined with a different --output path.")
		args.output = args.input

	if not args.input or not args.output:
		parser.error(
			"Provide --input and --output, use --pick-input / --pick-output, "
			"use --in-place with --input, or use --pick-folder."
		)

	process_images(
		known_dir=args.known,
		input_dir=args.input,
		output_dir=args.output,
		logs_dir="logs",
		tolerance=args.tolerance,
		model=args.model,
	)


if __name__ == "__main__":
	main()

