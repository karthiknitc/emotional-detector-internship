"""
Task 2 - Animal Detection Model (GUI)

Uses the custom-trained YOLOv8n weights (animal_best.pt) trained on the
7-class wild animal dataset: bear, cheetah, cow, elephant, lion, sheep, tigers.

- Carnivores are drawn in RED, other animals in GREEN.
- A pop-up shows how many carnivorous animals were detected.
- Works for both images and videos, with a live preview of the result.
"""

import os
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO

from detect import detect

# Weights are looked up next to this script, so it works from any working directory.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(BASE_DIR, "animal_best.pt")

# Must match the class names in data.yaml exactly (lowercase).
CARNIVORES = {"bear", "cheetah", "lion", "tigers"}

CONF_THRESHOLD = 0.25
RED = (0, 0, 255)      # BGR
GREEN = (0, 200, 0)    # BGR


class AnimalDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Task 2 - Animal Detection Model")
        self.root.geometry("980x720")

        self.model = None
        self.cap = None
        self.video_running = False
        self.video_max_carnivores = 0
        self.video_species_seen = set()

        self._build_ui()

        if os.path.exists(WEIGHTS_PATH):
            self._load_model(WEIGHTS_PATH)
        else:
            self.status_var.set(f"'{WEIGHTS_PATH}' not found - click 'Load Weights (.pt)'.")

    # ---------------- UI ----------------
    def _build_ui(self):
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="Load Weights (.pt)", command=self.load_weights).pack(side=tk.LEFT, padx=6)
        tk.Button(btn_frame, text="Detect in Image", command=self.detect_image).pack(side=tk.LEFT, padx=6)
        tk.Button(btn_frame, text="Detect in Video", command=self.detect_video).pack(side=tk.LEFT, padx=6)
        tk.Button(btn_frame, text="Stop Video", command=self.stop_video_with_summary).pack(side=tk.LEFT, padx=6)

        self.status_var = tk.StringVar(value="Ready.")
        tk.Label(self.root, textvariable=self.status_var, font=("Arial", 10, "bold")).pack(pady=2)

        self.result_var = tk.StringVar(value="")
        tk.Label(self.root, textvariable=self.result_var, font=("Arial", 11), fg="#b00020").pack(pady=2)

        legend = tk.Frame(self.root)
        legend.pack()
        tk.Label(legend, text="■ Carnivore", fg="red", font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=10)
        tk.Label(legend, text="■ Non-carnivore", fg="#00a000", font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=10)

        self.preview_label = tk.Label(self.root, bg="#222222")
        self.preview_label.pack(expand=True, fill=tk.BOTH, padx=12, pady=12)

    # ---------------- Model ----------------
    def _load_model(self, path):
        try:
            self.model = YOLO(path)
            self.status_var.set(f"Loaded weights: {os.path.basename(path)}")
        except Exception as e:
            self.model = None
            messagebox.showerror("Load Error", f"Could not load weights:\n{e}")

    def load_weights(self):
        path = filedialog.askopenfilename(filetypes=[("PyTorch Weights", "*.pt")])
        if path:
            self._load_model(path)

    def _require_model(self):
        if self.model is None:
            messagebox.showwarning("Model Missing", "Please load a trained .pt model first.")
            return False
        return True

    # ---------------- Detection ----------------
    def annotate_frame(self, frame, thorough=False):
        """Runs detection, draws boxes, returns (frame, carnivore_count, total_count, species_list)."""
        if thorough:    # single images: two passes (too slow for video)
            found = detect(self.model, frame, CONF_THRESHOLD)
        else:
            found = [(self.model.names[int(b.cls[0])], float(b.conf[0]), tuple(map(int, b.xyxy[0])))
                     for b in self.model(frame, conf=CONF_THRESHOLD, verbose=False)[0].boxes]
        carnivores = 0
        total = 0
        species_found = []

        for species, conf, (x1, y1, x2, y2) in found:

            is_carnivore = species.lower() in CARNIVORES
            color = RED if is_carnivore else GREEN
            total += 1
            species_found.append(species)
            if is_carnivore:
                carnivores += 1

            label = f"{species} {conf:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if is_carnivore else 2)

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            ty = max(y1, th + 8)
            cv2.rectangle(frame, (x1, ty - th - 8), (x1 + tw + 6, ty), color, -1)
            cv2.putText(frame, label, (x1 + 3, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return frame, carnivores, total, species_found

    def show_in_preview(self, bgr_frame):
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        w = max(self.preview_label.winfo_width(), 640)
        h = max(self.preview_label.winfo_height(), 420)
        img.thumbnail((w, h))
        imgtk = ImageTk.PhotoImage(image=img)
        self.preview_label.imgtk = imgtk  # keep a reference
        self.preview_label.configure(image=imgtk)

    # ---------------- Image ----------------
    def detect_image(self):
        if not self._require_model():
            return
        self._stop_video()

        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if not path:
            return

        frame = cv2.imread(path)
        if frame is None:
            messagebox.showerror("Error", "Could not read that image.")
            return

        annotated, carn_count, total, species = self.annotate_frame(frame, thorough=True)
        self.show_in_preview(annotated)

        summary = ", ".join(sorted(set(species))) if species else "none"
        self.status_var.set(f"Image: {os.path.basename(path)}")
        self.result_var.set(f"Animals: {total} | Carnivores: {carn_count} | Species: {summary}")
        messagebox.showinfo(
            "Carnivore Detection Summary",
            f"Number of carnivorous animals detected: {carn_count}\n"
            f"Total animals detected: {total}",
        )

    # ---------------- Video ----------------
    def detect_video(self):
        if not self._require_model():
            return
        self._stop_video()

        path = filedialog.askopenfilename(filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv")])
        if not path:
            return

        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            self.cap = None
            messagebox.showerror("Error", "Could not open that video.")
            return

        self.video_running = True
        self.video_max_carnivores = 0
        self.video_species_seen = set()
        self.status_var.set(f"Playing: {os.path.basename(path)}")
        self._update_video_frame()

    def _update_video_frame(self):
        if not self.video_running or self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            self._finish_video("Video finished")
            return

        annotated, carn_count, total, species = self.annotate_frame(frame)
        self.video_max_carnivores = max(self.video_max_carnivores, carn_count)
        self.video_species_seen.update(species)

        self.show_in_preview(annotated)
        self.result_var.set(
            f"This frame - Animals: {total}, Carnivores: {carn_count} | "
            f"Max carnivores in a frame: {self.video_max_carnivores}"
        )
        self.root.after(1, self._update_video_frame)

    def _stop_video(self):
        self.video_running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def _finish_video(self, title):
        self._stop_video()
        species = ", ".join(sorted(self.video_species_seen)) if self.video_species_seen else "none"
        self.status_var.set(title)
        messagebox.showinfo(
            "Carnivore Detection Summary",
            f"{title}\n\n"
            f"Max carnivorous animals in a single frame: {self.video_max_carnivores}\n"
            f"Species detected: {species}",
        )

    def stop_video_with_summary(self):
        if self.video_running:
            self._finish_video("Video stopped")


if __name__ == "__main__":
    root = tk.Tk()
    app = AnimalDetectorApp(root)
    root.mainloop()