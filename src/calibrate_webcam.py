import os
import glob
import cv2

import config
from calibration import calibrate_camera, save_calibration

# Calibrates the camera of the laptop in the same way as partA_calibration.ipynb calibrates the camera of the swings.
# The images of the board are taken from the video saved by record_board.py. The result is used by itself:
# load_calibration reads this file too, and every frame is corrected with the calibration of the camera it comes from

MAX_IMAGES = 40


def get_images(videopath: str, folder: str) -> list:
    cap = cv2.VideoCapture(videopath)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    # Frames with the board, spread over the whole video, so that the board is in many different positions
    found = [frame for frame in frames if cv2.findChessboardCorners(frame, config.WEBCAM_PATTERN_SIZE, None)[0]]
    step = max(1, len(found) // MAX_IMAGES)
    imgs = found[::step][:MAX_IMAGES]
    for k, img in enumerate(imgs):
        cv2.imwrite(os.path.join(folder, f"calib_{k:03d}.jpg"), img)
    print(f"{os.path.basename(videopath)}: {len(frames)} frames, board found in {len(found)}, {len(imgs)} images saved")
    return imgs


def main():
    folder = config.WEBCAM_CALIBRATION_IMAGES
    video = os.path.join(folder, "webcam_board.avi")
    if os.path.exists(video):
        imgs = get_images(video, folder)
    else:
        imgs = [cv2.imread(path) for path in sorted(glob.glob(os.path.join(folder, "calib_*.jpg")))]
    if len(imgs) == 0:
        print(f"There are no images of the board in {folder}: run record_board.py first")
        return
    # The size of the squares does not change the intrinsics or the distortion, only the position of the board
    rms, intrinsics, dist_coeffs, corners = calibrate_camera(imgs, config.WEBCAM_PATTERN_SIZE, config.SQUARE_SIZE)
    print(f"Images with the board found: {sum(found for found, _ in corners)} of {len(imgs)}")
    print(f"RMS reprojection error: {rms:.3f} px")
    print("Intrinsics:", intrinsics, sep="\n")
    print("Distortion coefficients:", dist_coeffs.ravel())
    # There is no scale: nothing is measured in millimetres with this camera
    save_calibration(config.WEBCAM_CALIBRATION_FILE, rms, intrinsics, dist_coeffs, imgs[0].shape[1::-1], None)
    print(f"Saved in {config.WEBCAM_CALIBRATION_FILE}")


if __name__ == "__main__":
    main()
