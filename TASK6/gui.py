"""Task 6 GUI: open a traffic image, preview it, and count cars and people.

Run:  python gui.py
"""
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

import pipeline as pl


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Car Colour Detection - Task 6")
        self.geometry("1100x700")
        self.analyzer = self.frame = self._photo = None

        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Button(top, text="Open Image", command=self.open_image).pack(side="left")
        self.detect_btn = ttk.Button(top, text="Detect", command=self.detect, state="disabled")
        self.detect_btn.pack(side="left", padx=6)
        self.status = tk.StringVar(value="Open a traffic image to start")
        ttk.Label(top, textvariable=self.status).pack(side="left", padx=10)

        self.result = tk.StringVar()
        ttk.Label(self, textvariable=self.result, font=("Segoe UI", 12, "bold"), width=22,
                  justify="left", anchor="nw", padding=8).pack(side="right", fill="y")
        self.preview = tk.Label(self, bg="#202020", fg="#bbbbbb", text="Image preview")
        self.preview.pack(side="left", fill="both", expand=True, padx=8, pady=(0, 8))

    def show(self, frame):
        self.update_idletasks()
        h, w = frame.shape[:2]
        s = min(max(self.preview.winfo_width() - 4, 200) / w, max(self.preview.winfo_height() - 4, 200) / h)
        small = cv2.resize(frame, (max(1, int(w * s)), max(1, int(h * s))))
        self._photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        self.preview.config(image=self._photo, text="")

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if not path:
            return
        try:
            rgb = np.array(Image.open(path).convert("RGB"))
        except Exception as e:
            messagebox.showerror("Cannot open image", str(e))
            return
        self.frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        self.show(self.frame)
        self.result.set("")
        self.status.set("Press Detect")
        self.detect_btn.config(state="normal")

    def detect(self):
        try:
            if self.analyzer is None:
                self.status.set("Loading models, please wait...")
                self.update()
                self.analyzer = pl.Analyzer()
            cars, people = self.analyzer.process(self.frame)
        except Exception as e:
            self.status.set("Detection failed")
            messagebox.showerror("Error", str(e))
            return
        self.show(pl.draw(self.frame, cars, people))
        self.result.set(pl.summary(cars, people))
        self.status.set("Red box: blue car | Blue box: other car | Green box: person")


if __name__ == "__main__":
    App().mainloop()
