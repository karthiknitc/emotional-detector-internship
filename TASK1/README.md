# Task 1: Attendance System

Recognises registered students from the webcam, records their emotion and time, and marks the others absent.

- Student recognition: LBPH face recogniser, trained on captured samples
- Emotion: the training project's CNN
- Works only from **9:30 AM to 10:00 AM**
- Output: `attendance_YYYY-MM-DD.csv`

Run `python attendance_system.py`, then: 1 register a student, 2 train, 3 start attendance (press `q` to save).

For testing only, option **5** turns on demo mode, which ignores the time limit. It is off by default.
