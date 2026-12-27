"""Record your own sign samples with the webcam.

Press 1-9 to pick a word, then SPACE to record a short burst. Q quits.
Record at least 5 bursts per word, moving and tilting your hand between bursts.
"""
import csv
import time

import cv2

import common as c

BURST = 40          # samples per burst
GAP = 0.08          # seconds between samples


def main():
    tracker = c.HandTracker()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Cannot open the webcam")
    c.DATA_CSV.parent.mkdir(exist_ok=True)
    counts = {w: 0 for w in c.WORDS}
    if c.DATA_CSV.exists():
        with open(c.DATA_CSV, newline="") as f:
            for row in csv.reader(f):
                counts[row[0]] = counts.get(row[0], 0) + 1
    word, left, last = c.WORDS[0], 0, 0.0
    with open(c.DATA_CSV, "a", newline="") as f:
        out = csv.writer(f)
        burst = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            hand = tracker.find(frame)
            if hand:
                if left and time.time() - last >= GAP:
                    out.writerow([word, burst, *c.features(*hand).round(5)])
                    counts[word] += 1
                    left, last = left - 1, time.time()
                c.draw_hand(frame, hand[0])
            view = cv2.flip(frame, 1)
            text = f"{word}: {counts[word]} samples" + (f"  RECORDING {left}" if left else "")
            menu = "  ".join(f"{i}:{w}" for i, w in enumerate(c.WORDS, 1))
            for y, line in ((30, text), (view.shape[0] - 15, menu)):
                cv2.putText(view, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow("Collect signs (SPACE record, Q quit)", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if ord("1") <= key < ord("1") + min(9, len(c.WORDS)):
                word, left = c.WORDS[key - ord("1")], 0
            if key == ord(" ") and not left:
                left, burst = BURST, int(time.time())
    cap.release()
    cv2.destroyAllWindows()
    print(counts)


if __name__ == "__main__":
    main()
