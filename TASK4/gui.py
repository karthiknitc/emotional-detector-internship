"""Task 4 GUI: upload a photo, preview it, and read the results in the output panel.

Run:  python gui.py
"""
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

import pipeline as pl


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Nationality and Emotion Detection - Task 4")
        self.geometry("1000x640")
        self.minsize(800, 500)
        self.analyzer = None
        self.frame = None
        self._photo = None

        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Button(top, text="Upload Image", command=self.upload).pack(side="left")
        self.detect_btn = ttk.Button(top, text="Detect", command=self.detect, state="disabled")
        self.detect_btn.pack(side="left", padx=6)
        self.status = tk.StringVar(value="Upload an image to start")
        ttk.Label(top, textvariable=self.status).pack(side="left", padx=10)

        body = ttk.Frame(self, padding=8)
        body.pack(fill="both", expand=True)
        side = ttk.LabelFrame(body, text="Results", padding=8)
        side.pack(side="right", fill="y")
        self.output = tk.Text(side, width=38, wrap="word", font=("Segoe UI", 11), state="disabled")
        scroll = ttk.Scrollbar(side, command=self.output.yview)
        self.output.config(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.output.pack(side="left", fill="y")
        self.preview = tk.Label(body, bg="#202020", fg="#bbbbbb", text="Image preview")
        self.preview.pack(side="left", fill="both", expand=True, padx=(0, 8))

        ttk.Label(self, text="Nationality is estimated from appearance and can be wrong.",
                  foreground="#666666").pack(pady=(0, 6))

    def show(self, frame):
        self.update_idletasks()
        h, w = frame.shape[:2]
        s = min(max(self.preview.winfo_width() - 4, 200) / w, max(self.preview.winfo_height() - 4, 200) / h)
        small = cv2.resize(frame, (max(1, int(w * s)), max(1, int(h * s))))
        self._photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        self.preview.config(image=self._photo, text="")

    def write(self, text):
        self.output.config(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert("1.0", text)
        self.output.config(state="disabled")

    def upload(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if not path:
            return
        try:  # PIL handles non-English file paths that cv2.imread cannot
            rgb = Image.open(path).convert("RGB")
        except Exception as e:
            messagebox.showerror("Cannot open image", str(e))
            return
        self.frame = cv2.cvtColor(pl.np.array(rgb), cv2.COLOR_RGB2BGR)
        self.show(self.frame)
        self.write("")
        self.status.set("Press Detect")
        self.detect_btn.config(state="normal")

    def detect(self):
        try:
            if self.analyzer is None:
                self.status.set("Loading models, please wait...")
                self.update()
                self.analyzer = pl.Analyzer()
            people = self.analyzer.process(self.frame)
        except Exception as e:
            self.status.set("Detection failed")
            messagebox.showerror("Error", str(e))
            return
        self.show(pl.draw(self.frame, people))
        self.write(pl.report(people))
        self.status.set(f"Faces found: {len(people)}")


if __name__ == "__main__":
    App().mainloop()
