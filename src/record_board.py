import os
import time
import cv2

import config
from utils import draw_text
from main import open_source

# Records 40 seconds of the camera of the laptop while the chessboard is moved in front of it.
# calibrate_webcam.py takes the calibration images from this video. 'q' stops before

SECONDS = 40


def main():
    cap = open_source(config.CAMERA_INDEX)
    if cap is None:
        return
    os.makedirs(config.WEBCAM_CALIBRATION_IMAGES, exist_ok=True)
    path = os.path.join(config.WEBCAM_CALIBRATION_IMAGES, "webcam_board.avi")
    out, start = None, time.time()
    while time.time() - start < SECONDS:
        ret, frame = cap.read()
        if not ret:
            break
        if out is None:
            out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 30, frame.shape[1::-1])
        out.write(frame)
        shown = frame.copy()
        left = int(SECONDS - (time.time() - start))
        draw_text(shown, f"Grabando: mueve el tablero por toda la imagen (quedan {left} s)", (10, 30), (0, 255, 0), 0.7)
        cv2.imshow("Tablero - 'q' para parar", shown)
        if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
            break
    cap.release()
    if out is not None:
        out.release()
    cv2.destroyAllWindows()
    print(f"Video saved in {path}")


if __name__ == "__main__":
    main()
