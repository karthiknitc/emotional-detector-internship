"""Drowsiness Detection GUI (Task 3).

Open an image or a video, see the annotated preview (green = awake, red = sleeping
with approximate age), and get a pop-up with the number of people, how many are
sleeping and their ages. For video the pop-up appears when the video ends or on Stop.

Run:  python gui.py
"""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

import pipeline as pl

PREVIEW_W, PREVIEW_H = 960, 560


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Drowsiness Detection - Task 3")
        self.geometry("1000x720")
        self.minsize(700, 560)

        self.analyzer = None
        self.msgs = queue.Queue()
        self.stop_event = threading.Event()
        self.busy = False
        self._photo = None

        self._build_ui()
        self._set_buttons(False)
        self.status.set("Loading models...")
        threading.Thread(target=self._load_models, daemon=True).start()
        self.after(30, self._poll)

    # ---- UI ------------------------------------------------------------------
    def _build_ui(self):
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        self.btn_img = ttk.Button(top, text="Open Image", command=self.open_image)
        self.btn_vid = ttk.Button(top, text="Open Video", command=self.open_video)
        self.btn_stop = ttk.Button(top, text="Stop", command=self.stop_video)
        for b in (self.btn_img, self.btn_vid, self.btn_stop):
            b.pack(side="left", padx=(0, 6))

        self.save_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Save result to results/", variable=self.save_var).pack(side="left", padx=10)

        ttk.Label(top, text="Confidence").pack(side="left", padx=(10, 4))
        self.conf_var = tk.DoubleVar(value=0.35)
        ttk.Scale(top, from_=0.10, to=0.90, variable=self.conf_var, length=140,
                  command=lambda v: self.conf_lbl.config(text=f"{float(v):.2f}")).pack(side="left")
        self.conf_lbl = ttk.Label(top, text="0.35", width=5)
        self.conf_lbl.pack(side="left")

        self.preview = tk.Label(self, bg="#202020", fg="#bbbbbb",
                                text="Open an image or a video to start")
        self.preview.pack(fill="both", expand=True, padx=8, pady=4)

        self.result_txt = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.result_txt, font=("Segoe UI", 11, "bold"),
                  justify="left").pack(fill="x", padx=10)

        self.status = tk.StringVar()
        ttk.Label(self, textvariable=self.status, relief="sunken", anchor="w").pack(fill="x", side="bottom")

    def _set_buttons(self, ready: bool):
        state = "normal" if ready and not self.busy else "disabled"
        self.btn_img.config(state=state)
        self.btn_vid.config(state=state)
        self.btn_stop.config(state="normal" if self.busy else "disabled")

    def _show(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        pw = max(self.preview.winfo_width(), 200)
        ph = max(self.preview.winfo_height(), 200)
        s = min(pw / w, ph / h)
        small = cv2.resize(frame_bgr, (max(1, int(w * s)), max(1, int(h * s))))
        self._photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        self.preview.config(image=self._photo, text="")

    # ---- model loading -------------------------------------------------------
    def _load_models(self):
        try:
            an = pl.Analyzer()
            self.msgs.put(("ready", an))
        except Exception as e:
            self.msgs.put(("fatal", str(e)))

    # ---- actions ---------------------------------------------------------------
    def open_image(self):
        path = filedialog.askopenfilename(title="Select an image",
                                          filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if path:
            self._start(self._image_job, path)

    def open_video(self):
        path = filedialog.askopenfilename(title="Select a video",
                                          filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv *.wmv")])
        if path:
            self._start(self._video_job, path)

    def stop_video(self):
        self.stop_event.set()

    def _start(self, job, path):
        self.busy = True
        self.stop_event.clear()
        self._set_buttons(True)
        self.analyzer.conf = float(self.conf_var.get())
        self.result_txt.set("")
        self.status.set(f"Processing {Path(path).name} ...")
        threading.Thread(target=job, args=(path,), daemon=True).start()

    # ---- workers (never touch Tk widgets; talk through the queue) ---------------
    def _image_job(self, path):
        try:
            frame = cv2.imread(path)
            if frame is None:
                raise ValueError("Could not read this image.")
            res = self.analyzer.process(frame)
            out = pl.draw(frame, res)
            saved = ""
            if self.save_var.get():
                pl.RESULTS_DIR.mkdir(exist_ok=True)
                sp = pl.RESULTS_DIR / f"{Path(path).stem}_result.jpg"
                cv2.imwrite(str(sp), out)
                saved = f"\n\nSaved: {sp}"
            self.msgs.put(("frame", out))
            self.msgs.put(("done", "Detection result", pl.image_summary(res) + saved))
        except Exception as e:
            self.msgs.put(("error", str(e)))

    def _video_job(self, path):
        cap = writer = None
        try:
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                raise ValueError("Could not open this video.")
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            saved = ""
            if self.save_var.get():
                pl.RESULTS_DIR.mkdir(exist_ok=True)
                sp = pl.RESULTS_DIR / f"{Path(path).stem}_result.mp4"
                writer = cv2.VideoWriter(str(sp), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                saved = f"\n\nSaved: {sp}"

            self.analyzer.reset_tracking()
            summary = pl.VideoSummary()
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                res = self.analyzer.process(frame, track=True)
                summary.update(res)
                out = pl.draw(frame, res)
                if writer is not None:
                    writer.write(out)
                if self.msgs.qsize() < 3:          # drop preview frames if the GUI lags
                    self.msgs.put(("frame", out))
                    self.msgs.put(("live", f"Frame {summary.frames}" + (f"/{total}" if total else "") +
                                   f"   People: {res.total}   Sleeping: {res.sleeping_count}"))
            stopped = self.stop_event.is_set()
            title = "Video stopped" if stopped else "Video finished"
            self.msgs.put(("done", title, summary.text() + saved))
        except Exception as e:
            self.msgs.put(("error", str(e)))
        finally:
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.release()

    # ---- main-thread message pump -----------------------------------------------
    def _poll(self):
        try:
            while True:
                msg = self.msgs.get_nowait()
                kind = msg[0]
                if kind == "ready":
                    self.analyzer = msg[1]
                    self.status.set("Ready." + ("  (some models could not be loaded)"
                                                if (self.analyzer.age_error or self.analyzer.face_error) else ""))
                    self._set_buttons(True)
                    if self.analyzer.face_error:
                        messagebox.showwarning("Face finder", self.analyzer.face_error)
                    if self.analyzer.age_error:
                        messagebox.showwarning("Age model", self.analyzer.age_error +
                                               "\n\nSleeping people will be shown without an age.")
                elif kind == "fatal":
                    self.status.set("Could not load models")
                    messagebox.showerror("Model error", msg[1])
                elif kind == "frame":
                    self._show(msg[1])
                elif kind == "live":
                    self.result_txt.set(msg[1])
                elif kind == "done":
                    self.busy = False
                    self._set_buttons(True)
                    self.status.set("Done.")
                    self.result_txt.set(msg[2].split("\n\nSaved")[0].replace("\n", "     "))
                    messagebox.showinfo(msg[1], msg[2])
                elif kind == "error":
                    self.busy = False
                    self._set_buttons(True)
                    self.status.set("Error")
                    messagebox.showerror("Error", msg[1])
        except queue.Empty:
            pass
        self.after(30, self._poll)


if __name__ == "__main__":
    App().mainloop()