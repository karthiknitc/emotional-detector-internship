import os
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
from ultralytics import YOLO

WEIGHTS_PATH = "runs_animal/custom_animal_detector/weights/best.pt"
CARNIVORES = {"lion", "tiger", "leopard", "cheetah", "wolf", "fox", "hyena", "bear", "crocodile", "jaguar"}


class AnimalDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Task 2 - Animal Detection Model")
        self.root.geometry("920x660")

        self.model = YOLO(WEIGHTS_PATH) if os.path.exists(WEIGHTS_PATH) else None
        self.cap = None
        self.video_carnivore_count = 0
        self.popup_shown_for_video = False

        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="Load Custom Weights (.pt)", command=self.load_weights).pack(side=tk.LEFT, padx=6)
        tk.Button(btn_frame, text="Detect in Image", command=self.detect_image).pack(side=tk.LEFT, padx=6)
        tk.Button(btn_frame, text="Detect in Video", command=self.detect_video).pack(side=tk.LEFT, padx=6)
        tk.Button(btn_frame, text="Stop Video", command=self.stop_video).pack(side=tk.LEFT, padx=6)

        self.status_var = tk.StringVar(
            value=f"Loaded weights: {WEIGHTS_PATH}" if self.model else "No custom weights found yet — click 'Load Custom Weights (.pt)'."
        )
        tk.Label(root, textvariable=self.status_var, font=("Arial", 10, "bold")).pack(pady=4)

        self.preview_label = tk.Label(root, bg="#222222")
        self.preview_label.pack(expand=True, fill=tk.BOTH, padx=12, pady=12)

    def load_weights(self):
        path = filedialog.askopenfilename(filetypes=[("PyTorch Weights", "*.pt")])
        if path:
            self.model = YOLO(path)
            self.status_var.set(f"Loaded weights: {os.path.basename(path)}")

    def annotate_frame(self, frame):
        carnivores_in_frame = 0
        results = self.model(frame, verbose=False)[0]

        for box in results.boxes:
            cls_id = int(box.cls[0])
            species = self.model.names[cls_id]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            is_carnivore = species.lower() in CARNIVORES
            if is_carnivore:
                carnivores_in_frame += 1
                color = (0, 0, 255)  # Red in BGR
            else:
                color = (0, 200, 0)  # Green for non-carnivores

            label = f"{species} ({conf:.2f})"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        return frame, carnivores_in_frame

    def show_in_preview(self, bgr_frame):
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        w = max(self.preview_label.winfo_width(), 640)
        h = max(self.preview_label.winfo_height(), 420)
        img.thumbnail((w, h))
        imgtk = ImageTk.PhotoImage(image=img)
        self.preview_label.imgtk = imgtk
        self.preview_label.configure(image=imgtk)

    def detect_image(self):
        if not self.model:
            messagebox.showwarning("Model Missing", "Please load a trained .pt model first.")
            return
        self.stop_video()
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if not path:
            return

        frame = cv2.imread(path)
        annotated, carn_count = self.annotate_frame(frame)
        self.show_in_preview(annotated)
        self.status_var.set(f"Image processed | Carnivores detected: {carn_count}")
        messagebox.showinfo("Carnivore Detection Summary", f"Detected carnivorous animals: {carn_count}")

    def detect_video(self):
        if not self.model:
            messagebox.showwarning("Model Missing", "Please load a trained .pt model first.")
            return
        self.stop_video()
        path = filedialog.askopenfilename(filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv")])
        if not path:
            return

        self.cap = cv2.VideoCapture(path)
        self.video_carnivore_count = 0
        self.popup_shown_for_video = False
        self.update_video_frame()

    def update_video_frame(self):
        if self.cap is None:
            return
        ret, frame = self.cap.read()
        if not ret:
            self.stop_video()
            if not self.popup_shown_for_video:
                self.popup_shown_for_video = True
                messagebox.showinfo(
                    "Carnivore Detection Summary",
                    f"Video finished | Total carnivorous animals detected: {self.video_carnivore_count}"
                )
            return

        annotated, carn_count = self.annotate_frame(frame)
        self.video_carnivore_count = max(self.video_carnivore_count, carn_count)
        self.show_in_preview(annotated)
        self.status_var.set(f"Playing video | Max carnivores in a frame so far: {self.video_carnivore_count}")
        self.root.after(15, self.update_video_frame)

    def stop_video(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


if __name__ == "__main__":
    root = tk.Tk()
    app = AnimalDetectorApp(root)
    root.mainloop()