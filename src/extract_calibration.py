import os
import glob
import cv2

import config

# Gets the calibration images from a video of the chessboard. The video must be recorded with the camera of the
# swings and in the same mode (iPhone: slow motion 1080p at 240 fps, 1x lens, same orientation as the swings).
# Then partA_calibration.ipynb calibrates with these images

CALIBRATION_VIDEO = os.path.join(config.DATA_PATH, "calibration", "calibration.mov")
SCALE_VIDEO = None   # video of the board where the player stands, facing the camera (None = not recorded yet)
MAX_IMAGES = 40


def save_board_frames(videopath: str, folder: str, name: str, max_images: int) -> int:
    cap = cv2.VideoCapture(videopath)
    if not cap.isOpened():
        print(f"Could not open the video ({videopath}).")
        return 0
    # Frames spread over the whole video, so that the board is in many different positions
    step = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // max_images)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
    saved = 0
    i = 0
    while saved < max_images:
        ret, frame = cap.read()
        if not ret:
            break
        if i % step == 0:
            found, _ = cv2.findChessboardCorners(frame, config.PATTERN_SIZE, None, flags)
            if found:
                filename = f"{name}_{saved:03d}.jpg" if max_images > 1 else f"{name}.jpg"
                cv2.imwrite(os.path.join(folder, filename), frame)
                saved += 1
        i += 1
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    print(f"{os.path.basename(videopath)}: size {size}, {saved} images with the board saved")
    return saved


if __name__ == "__main__":
    folder = os.path.join(config.DATA_PATH, "calibration")
    # The images of the previous calibration are deleted: they belong to another camera
    for path in glob.glob(os.path.join(folder, "calib_*.jpg")) + glob.glob(os.path.join(folder, "scale.jpg")):
        os.remove(path)

    saved = save_board_frames(CALIBRATION_VIDEO, folder, "calib", MAX_IMAGES)
    if saved < 10:
        print("Warning: at least 10 images are needed for a good calibration (15-20 is better)")
    if SCALE_VIDEO is not None:
        save_board_frames(SCALE_VIDEO, folder, "scale", 1)
