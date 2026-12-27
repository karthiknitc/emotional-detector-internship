"""Main menu: pick which task to run.

Run from the repository root:  python main.py
Each task opens in its own process, so one task's libraries or errors do not affect the others.
"""
import os
import subprocess
import sys
import tempfile
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

ROOT = Path(__file__).resolve().parent

# title, note, folder, script
TASKS = [
    ("Training project: Emotion Detector", "Detect the emotion in a photo", ".", "gui.py"),
    ("Task 1: Attendance System", "Console menu. Attendance works 9:30 - 10:00 AM", "TASK1", "attendance_system.py"),
    ("Task 2: Animal Detection", "Images and video, carnivores in red", "TASK2", "animal_detector_gui.py"),
    ("Task 3: Drowsiness Detection", "Asleep or awake, with age", "TASK3", "gui.py"),
    ("Task 4: Nationality Detection", "Estimate from a photo, with emotion", "TASK4", "gui.py"),
    ("Task 5: Sign Language Detection", "Image and live camera, 6 PM - 10 PM", "TASK5", "gui.py"),
    ("Task 6: Car Colour Detection", "Count cars and people at a signal", "TASK6", "gui.py"),
]
CONSOLE_SCRIPT = "attendance_system.py"

# keeps the new window open if the console task fails
RUN_CONSOLE = ("import runpy, traceback\n"
               "try:\n"
               f"    runpy.run_path('{CONSOLE_SCRIPT}', run_name='__main__')\n"
               "except Exception:\n"
               "    traceback.print_exc()\n"
               "    input('Press Enter to close')\n")


class Menu(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Internship Project - Choose a Task")
        self.resizable(False, False)
        self.running = {}
        ttk.Label(self, text="Choose a task to run", font=("Segoe UI", 16, "bold"), padding=12).pack()
        for title, note, folder, script in TASKS:
            row = ttk.Frame(self, padding=(16, 4))
            row.pack(fill="x")
            ttk.Button(row, text="Open", command=lambda a=(title, folder, script): self.open(*a)).pack(side="right")
            ttk.Label(row, text=title, font=("Segoe UI", 11, "bold")).pack(anchor="w")
            ttk.Label(row, text=note, foreground="#555555").pack(anchor="w")
        self.status = tk.StringVar(value="Models can take a while to load the first time.")
        ttk.Label(self, textvariable=self.status, padding=10, width=60).pack()
        self.after(1000, self.watch)

    def open(self, title, folder, script):
        old = self.running.get(title)
        if old and old[0].poll() is None:
            self.status.set(f"{title} is already open.")
            return
        cwd = ROOT / folder
        if script == CONSOLE_SCRIPT:
            flags = subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0
            proc, log = subprocess.Popen([sys.executable, "-c", RUN_CONSOLE], cwd=cwd, creationflags=flags), None
            if os.name != "nt":
                self.status.set("Use the terminal you started the menu from.")
        else:
            log = tempfile.TemporaryFile()
            proc = subprocess.Popen([sys.executable, script], cwd=cwd, stderr=log)
        self.running[title] = (proc, log)
        self.status.set(f"Opening {title} ...")

    def watch(self):
        for title, (proc, log) in list(self.running.items()):
            code = proc.poll()
            if code is None:
                continue
            del self.running[title]
            if log:
                if code != 0:
                    log.seek(0)
                    messagebox.showerror(f"{title} stopped", log.read().decode(errors="replace")[-1500:])
                log.close()
        self.after(1000, self.watch)


if __name__ == "__main__":
    Menu().mainloop()
