import sys
import time
import cv2

# Measures how many frames per second really arrive from every camera of the computer (the webcam, and the phone
# when it is connected as a webcam). A swing needs many frames per second, so this decides which camera can be used.
# Something has to move in front of the camera during the test: a camera can repeat the same frame several times,
# and only the frames that are different from the previous one count

ASKED_FPS = 240          # frames per second asked to the camera (it gives the closest it can)
ASKED_SIZE = (1280, 720)
SECONDS = 4
CLIP_SIZE = (640, 360)   # size of the frames saved in the clip

if __name__ == "__main__":
    for index in range(4):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
        if not cap.isOpened():
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, ASKED_SIZE[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ASKED_SIZE[1])
        cap.set(cv2.CAP_PROP_FPS, ASKED_FPS)
        # The first frames are slow (the camera is starting), so they are not counted
        for _ in range(10):
            cap.read()
        print(f"Camera {index}: move your hand in front of it for {SECONDS} seconds...")
        frames = []
        different = 0
        size = None
        start = time.time()
        while time.time() - start < SECONDS:
            ret, frame = cap.read()
            if not ret:
                break
            size = frame.shape[1::-1]
            small = cv2.resize(frame, CLIP_SIZE)
            # A repeated frame is exactly equal to the previous one
            if not frames or cv2.absdiff(small, frames[-1]).max() > 0:
                different += 1
            frames.append(small)
        elapsed = time.time() - start
        cap.release()
        if not frames:
            print(f"Camera {index}: opened, but it gives no image")
            continue
        print(f"Camera {index}: size {size[0]} x {size[1]}, {len(frames) / elapsed:.0f} frames per second received, "
              f"{different / elapsed:.0f} of them different")
        # The frames are saved in a clip, to look at them one by one
        out = cv2.VideoWriter(f"camera_{index}.avi", cv2.VideoWriter_fourcc(*'MJPG'), 30, CLIP_SIZE)
        for frame in frames:
            out.write(frame)
        out.release()
    print("Done. What every camera has seen is saved as camera_<number>.avi")
