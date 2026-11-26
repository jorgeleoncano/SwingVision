import os
import glob

import config
from calibration import load_calibration
from comparison import register_reference, build_reference, compare, summarise, report_lines

# Offline step, like the calibration: it is run once, before using the system.
# It analyses the swings of the reference player and saves the reference used in the comparison

# One line per swing: (video in data/videos/reference, (second where the player is already still, second where the
# swing has ended)). With None, every video of the folder is one swing
REFERENCE_SWINGS = [
    ("IMG_2605.mov", (9.5, 14.5)),
    ("IMG_2605.mov", (36.5, 42.0)),
    ("IMG_2605.mov", (63.5, 69.5)),
    ("IMG_2605.mov", (80.0, 85.8)),
]

if __name__ == "__main__":
    calib = load_calibration()
    folder = os.path.join(config.DATA_PATH, "videos", "reference")
    if REFERENCE_SWINGS is not None:
        videos = [(os.path.join(folder, name), window) for name, window in REFERENCE_SWINGS]
    else:
        videos = [(videopath, None) for videopath in sorted(glob.glob(os.path.join(folder, "*.mp4")))]
    print(f"{len(videos)} reference swings")
    swings_measures = register_reference(videos, calib) if videos else []

    # Check of the reference: every swing is compared with a reference made with the other ones, as if it was the
    # swing of another player. If the reference is consistent, all of them get a score close to 10
    lines = []
    for k, measures in enumerate(swings_measures if len(swings_measures) > 2 else []):
        others = {"measures": build_reference(swings_measures[:k] + swings_measures[k + 1:])}
        rows = compare(measures, others)
        lines += [f"Swing {k + 1} frente a los demas"] + [line for line, level in report_lines(rows, summarise(rows))] + [""]
        print(f"Swing {k + 1} against the other ones: {summarise(rows)['score']:.1f}")
    with open(os.path.join(config.REFERENCE_PATH, "validation.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
