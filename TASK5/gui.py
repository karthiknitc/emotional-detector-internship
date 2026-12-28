"""Task 5 GUI: sign language from an uploaded image or the live camera (6 PM - 10 PM only)."""
import tkinter as tk
from collections import Counter, deque
from tkinter import filedialog, messagebox, ttk

import cv2
import joblib
import numpy as np
from PIL import Image, ImageTk

import common as c

MIN_CONF = 0.60       # below this the sign is reported as unknown


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Sign Language Detection - Task 5")
        self.geometry("900x680")
        self.tracker = self.model = self.cap = None
        self.history = deque(maxlen=9)
        self._photo = None

        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        self.btn_img = ttk.Button(top, text="Upload Image", command=self.upload)
        self.btn_cam = ttk.Button(top, text="Start Camera", command=self.start_camera)
        self.btn_stop = ttk.Button(top, text="Stop Camera", command=self.stop_camera, state="disabled")
        for b in (self.btn_img, self.btn_cam, self.btn_stop):
            b.pack(side="left", padx=(0, 6))
        self.demo = tk.BooleanVar(value=False)      # testing only
        ttk.Checkbutton(top, text="Demo mode (ignore time limit)", variable=self.demo).pack(side="right")
        self.status = tk.StringVar()
        ttk.Label(top, textvariable=self.status).pack(side="left", padx=10)

        self.result = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.result, font=("Segoe UI", 22, "bold")).pack(side="bottom", pady=12)
        self.preview = tk.Label(self, bg="#202020", fg="#bbbbbb", text="Preview")
        self.preview.pack(fill="both", expand=True, padx=8)

        self.protocol("WM_DELETE_WINDOW", self.close)
        self.check_time()

    # ---- time window ---------------------------------------------------------
    def open_now(self):
        return self.demo.get() or c.is_open()

    def check_time(self):
        if self.open_now():
            self.btn_img.config(state="normal")
            self.btn_cam.config(state="disabled" if self.cap else "normal")
            self.status.set("Demo mode: time limit off" if self.demo.get() else "Open (6 PM - 10 PM)")
        else:
            self.stop_camera()
            self.btn_img.config(state="disabled")
            self.btn_cam.config(state="disabled")
            self.status.set("Closed. This app works only from 6 PM to 10 PM.")
        self.after(1000, self.check_time)

    # ---- prediction ----------------------------------------------------------
    def load(self):
        if self.model is None:
            if not c.MODEL_FILE.exists():
                raise FileNotFoundError("No trained model. Run collect.py, then train.py.")
            self.tracker = c.HandTracker()
            self.model = joblib.load(c.MODEL_FILE)

    def predict(self, frame):
        """Draw the hand on the frame and return (word or None, confidence)."""
        hand = self.tracker.find(frame)
        if hand is None:
            return None, 0.0
        probs = self.model.predict_proba(c.features(*hand)[None])[0]
        c.draw_hand(frame, hand[0])
        k = int(np.argmax(probs))
        word = self.model.classes_[k] if probs[k] >= MIN_CONF else "Unknown sign"
        return str(word), float(probs[k])

    def show(self, frame):
        self.update_idletasks()
        h, w = frame.shape[:2]
        s = min(max(self.preview.winfo_width() - 4, 200) / w, max(self.preview.winfo_height() - 4, 200) / h)
        small = cv2.resize(frame, (max(1, int(w * s)), max(1, int(h * s))))
        self._photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        self.preview.config(image=self._photo, text="")

    # ---- actions -------------------------------------------------------------
    def upload(self):
        if not self.open_now():
            return
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if not path or not self.open_now():
            return
        self.stop_camera()
        try:
            self.load()
            frame = cv2.cvtColor(np.array(Image.open(path).convert("RGB")), cv2.COLOR_RGB2BGR)
            word, conf = self.predict(frame)
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return
        self.show(frame)
        self.result.set(f"{word}  ({conf:.0%})" if word else "No hand found")

    def start_camera(self):
        if not self.open_now() or self.cap:
            return
        try:
            self.load()
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Error", "Cannot open the webcam")
            return
        self.cap = cap
        self.history.clear()
        self.btn_cam.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.next_frame(cap)

    def next_frame(self, cap):
        if self.cap is not cap:
            return
        if not self.open_now():
            self.stop_camera()
            return
        ok, frame = cap.read()
        if not ok:
            self.stop_camera()
            return
        word, _ = self.predict(frame)       # before mirroring, so left/right hand stays correct
        self.history.append(word)
        best, n = Counter(self.history).most_common(1)[0]
        self.result.set(best if best and n >= 5 else ("..." if word else "No hand found"))
        self.show(cv2.flip(frame, 1))
        self.after(15, self.next_frame, cap)

    def stop_camera(self):
        if self.cap:
            self.cap.release()
            self.cap = None
            self.btn_stop.config(state="disabled")

    def close(self):
        self.stop_camera()
        if self.tracker:
            self.tracker.detector.close()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
