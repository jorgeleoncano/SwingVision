import time
import cv2

import config
from utils import draw_text
from calibration import prepare_frame
from security import find_candidates, is_card, detect_card, draw_detection, SequenceDecoder
from main import open_source

# Test of the security block alone, with the real cards and the real camera.
# It shows the values the detector measures, to adjust the thresholds of config.py.
# 'r' deletes the sequence, 's' saves the current frame, 'q' quits


def describe(candidate: dict) -> str:
    # Values compared with SHAPE_NAMES, MIN_SOLIDITY, POLYGON_FILL, MIN_SIDE_RATIO, MIN_RADIUS_RATIO, MIN_PAPER_AROUND,
    # MAX_INK_RATIO and INK_MAX_CHROMA
    x, y, w, h = cv2.boundingRect(candidate["contour"])
    return (f"({x},{y}) area {cv2.contourArea(candidate['contour']):.0f} | sides {candidate['sides']} | "
            f"solidity {candidate['solidity']:.2f} | fill {candidate['fill']:.2f} | side ratio {candidate['side_ratio']:.2f} | "
            f"radius ratio {candidate['radius_ratio']:.2f} | paper {candidate['paper']:.2f} | ink ratio {candidate['ink_ratio']:.2f} | "
            f"chroma {candidate['chroma']:.0f}")


def main(source=config.CAMERA_INDEX):
    cap = open_source(source)
    if cap is None:
        return
    decoder = SequenceDecoder()
    saved = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = prepare_frame(frame, None)   # no calibration here: only the detector is being tested
        original = frame.copy()
        shape, polygon = detect_card(frame)
        decoder.update(shape, time.time())

        # The largest candidates, to see which check fails
        candidates = sorted(find_candidates(frame), key=lambda c: cv2.contourArea(c["contour"]), reverse=True)[:3]
        lines = [describe(candidate) for candidate in candidates] if candidates else ["No dark region with the size of a shape"]
        for candidate in candidates:
            cv2.drawContours(frame, [candidate["contour"]], -1, (0, 255, 0) if is_card(candidate) else (0, 0, 255), 1)

        draw_detection(frame, shape, polygon)
        decoder.draw(frame)
        for k, line in enumerate(lines):
            draw_text(frame, line, (10, frame.shape[0] - 15 - 22 * k), scale=0.5, thickness=1)
        cv2.imshow("Security test - 'q' to quit", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        if key == ord('r'):
            decoder.reset()
        if key == ord('s'):
            cv2.imwrite(f"security_{saved:02d}.png", original)
            print(f"security_{saved:02d}.png saved | detected: {shape} |", " || ".join(lines))
            saved += 1
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # Same camera index that works in test.py
    main(config.CAMERA_INDEX)
