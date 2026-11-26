import os
import glob
import numpy as np

import config
from calibration import load_calibration
from swing import analyse_video, detect_positions, compute_measures
from comparison import load_reference, compare, summarise, save_results

# Analyses every recorded swing of every player and writes the table of results.
# The videos go in data/videos/player/<name of the player>

# One line per swing: (player, video, (start, end) of the swing in seconds). With None, every .mp4 of every folder is one swing
PLAYER_SWINGS = [
    ("con_experiencia", "IMG_2605_4.mov", None),
    ("sin_experiencia", "IMG_2605_5.mov", None),
]


def evaluate_video(videopath: str, window: tuple, calib: dict, reference: dict, folder: str):
    swing = analyse_video(videopath, calib, window, config.PLAYER_MARKERS)
    positions = detect_positions(swing) if swing is not None else None
    if positions is None:
        return None
    measures = compute_measures(swing, positions)
    cm_per_unit = swing["height"] * swing["mm_per_px"] / 10 if swing["mm_per_px"] is not None else None
    rows = compare(measures, reference, cm_per_unit)
    summary = summarise(rows)
    save_results(folder, swing, positions, reference, rows, summary)
    return summary


if __name__ == "__main__":
    calib = load_calibration()
    reference = load_reference()
    folder = os.path.join(config.DATA_PATH, "videos", "player")
    swings = PLAYER_SWINGS
    if swings is None:
        swings = [(os.path.basename(os.path.dirname(videopath)), os.path.basename(videopath), None)
                  for videopath in sorted(glob.glob(os.path.join(folder, "*", "*.mp4")))]
    lines = ["player,swing,score,bien,a mejorar,mal,no visible,worst measure"]
    print(f"{'player':12s} {'swing':10s} {'score':>5s} {'bien':>5s} {'a mejorar':>10s} {'mal':>4s} {'no visible':>11s}  worst measure")
    scores = {}
    for player, video, window in swings if reference is not None else []:
        number = len(scores.setdefault(player, [])) + 1
        name = f"swing_{number:02d}"
        summary = evaluate_video(os.path.join(folder, player, video), window, calib, reference, os.path.join(config.RESULTS_PATH, player, name))
        if summary is None:
            print(f"{player:12s} {name:10s} swing not detected")
            scores[player].append(np.nan)
            continue
        counts = summary["counts"]
        worst = summary["priorities"][0] if summary["priorities"] else None
        worst_text = f"{worst['position']} {worst['label']}: {worst['text']}".strip() if worst is not None else "-"
        print(f"{player:12s} {name:10s} {summary['score']:5.1f} {counts['bien']:5d} {counts['a mejorar']:10d} {counts['mal']:4d} {counts['no visible']:11d}  {worst_text}")
        lines.append(f"{player},{name},{summary['score']:.2f},{counts['bien']},{counts['a mejorar']},{counts['mal']},{counts['no visible']},{worst_text}")
        scores[player].append(summary["score"])
    for player, values in scores.items():
        if not np.isnan(values).all():
            result = "aprobado" if np.nanmean(values) >= config.PASS_SCORE else "suspenso"
            print(f"{player:12s} {'MEAN':10s} {np.nanmean(values):5.1f}   {result} (min {np.nanmin(values):.1f}, max {np.nanmax(values):.1f}, {len(values)} swings)")
            lines.append(f"{player},MEAN,{np.nanmean(values):.2f},,,,,")
    with open(os.path.join(config.RESULTS_PATH, "players.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("Table saved in", os.path.join(config.RESULTS_PATH, "players.csv"))
