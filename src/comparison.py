import os
import json
import cv2
import numpy as np
from typing import List
import matplotlib.pyplot as plt

import config
from utils import draw_text
from swing import analyse_video, detect_positions, compute_measures, get_position_images

# name: (label, kind of tolerance, unit, text if the value is higher than the reference, text if it is lower)
MEASURE_INFO = {
    "hands_x": ("manos (horizontal)", "position", "cm", "más a la derecha", "más a la izquierda"),
    "hands_y": ("manos (altura)", "position", "cm", "más altas", "más bajas"),
    "head_x": ("cabeza (horizontal)", "position", "cm", "más a la derecha", "más a la izquierda"),
    "head_y": ("cabeza (altura)", "position", "cm", "más alta", "más baja"),
    "club": ("giro del palo", "angle", "grados", "más giro", "menos giro"),
    "sway": ("desplazamiento lateral", "position", "cm", "más a la derecha", "más a la izquierda"),
    "tilt": ("inclinación del cuerpo", "angle", "grados", "más a la derecha", "más a la izquierda"),
    "tempo": ("tempo", "tempo", "", "subida más lenta", "subida más rápida"),
    "hands_speed": ("velocidad de las manos", "hands_speed", "m/s", "más rápidas", "más lentas"),
    "club_speed": ("velocidad del palo", "club_speed", "m/s", "más rápido", "más lento"),
    "club_peak": ("velocidad máxima", "time", "ms", "más tarde", "antes"),
}
POSITION_NAMES = {"P1": "address", "P2": "palo horizontal (subida)", "P4": "cima",
                  "P6": "palo horizontal (bajada)", "P7": "impacto"}
LEVEL_COLORS = {"bien": (0, 200, 0), "a mejorar": (0, 190, 255), "mal": (0, 0, 255), "no visible": (160, 160, 160)}   # BGR


def build_reference(swings_measures: List) -> dict:
    reference = {}
    for key in sorted(set().union(*swings_measures)):
        values = [measures[key] for measures in swings_measures if key in measures]
        # A measure that is not seen in some swing is kept if at least two swings have it
        if len(values) >= min(2, len(swings_measures)):
            reference[key] = (float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)
    return reference


def register_reference(videos: List, calib: dict, folder: str = config.REFERENCE_PATH):
    """videos - list of (videopath, window), one swing each. window = (start, end) in seconds, or None"""
    os.makedirs(folder, exist_ok=True)
    swings_measures, drawings = [], []
    for videopath, window in videos:
        name = os.path.basename(videopath) + (f" {window}" if window is not None else "")
        swing = analyse_video(videopath, calib, window)
        positions = detect_positions(swing) if swing is not None else None
        if positions is None:
            print(f"{name}: swing not detected, ignored")
            continue
        swings_measures.append(compute_measures(swing, positions))
        print(f"{name}: P frames {positions}")
        # What is needed to draw this swing as the ghost
        images = get_position_images(swing, positions)
        drawings.append({"masks": {position: silhouette for position, (frame, foreground, silhouette) in images.items()},
                         "strobe": make_strobe(images, swing["background"]),
                         "data": {"origin": swing["origin"].tolist(), "height": float(swing["height"]),
                                  "points": {position: {"hands": swing["hands"][i].tolist(), "club": swing["club_end"][i].tolist()}
                                             for position, i in positions.items() if i is not None},
                                  "curve": get_speed_curve(swing, positions)}})
    if not swings_measures:
        print("No swing detected: the reference has not been saved")
        return swings_measures

    measures = build_reference(swings_measures)
    # The swing drawn as the ghost is the one that looks most like the mean of all of them
    scores = [summarise(compare(swing_measures, {"measures": measures}))["score"] for swing_measures in swings_measures]
    best = drawings[int(np.argmax(scores))]
    for position, silhouette in best["masks"].items():
        if silhouette is not None:
            cv2.imwrite(os.path.join(folder, f"{position}.png"), silhouette)
    cv2.imwrite(os.path.join(folder, "strobe.png"), best["strobe"])
    data = {"n": len(swings_measures), "ghost": int(np.argmax(scores)) + 1, "measures": measures, **best["data"]}
    with open(os.path.join(folder, "reference.json"), "w") as f:
        json.dump(data, f, indent=2)
    print(f"Reference saved in {folder} ({data['n']} swings, the ghost is swing {data['ghost']})")
    return swings_measures


def load_reference(folder: str = config.REFERENCE_PATH):
    path = os.path.join(folder, "reference.json")
    if not os.path.exists(path):
        print("Warning: there is no reference, run register_reference.py first")
        return None
    with open(path) as f:
        reference = json.load(f)
    reference["masks"] = {name: cv2.imread(os.path.join(folder, f"{name}.png"), cv2.IMREAD_GRAYSCALE) for name in config.POSITIONS}
    reference["strobe"] = cv2.imread(os.path.join(folder, "strobe.png"))
    return reference


def load_live_reference() -> List:
    """Measures of the slow swings saved in live mode as reference, one dictionary per swing"""
    if not os.path.exists(config.LIVE_REFERENCE_FILE):
        return []
    with open(config.LIVE_REFERENCE_FILE) as f:
        return json.load(f)


def save_live_reference(swings_measures: List):
    os.makedirs(os.path.dirname(config.LIVE_REFERENCE_FILE), exist_ok=True)
    with open(config.LIVE_REFERENCE_FILE, "w") as f:
        json.dump(swings_measures, f, indent=2)


def get_live_reference(reference: dict, swings_measures: List) -> dict:
    """The reference of the live mode: the slow swings saved in live mode (same camera, same place and same speed
    as the player), or the reference of the recorded swings while there are not enough of them"""
    if len(swings_measures) >= config.LIVE_REFERENCE_SWINGS:
        return {"measures": build_reference(swings_measures)}
    return reference


def evaluate(value: float, mean: float, std: float, kind: str, one_sided: bool = False, k_verde: float = config.K_VERDE,
             k_rojo: float = config.K_ROJO):
    """Returns the level, the difference with the reference and z: that difference measured in green tolerances"""
    green = max(k_verde * std, config.TOL_MIN[kind])   # up to here: bien
    red = green * k_rojo / k_verde                     # from here on: mal
    difference = value - mean
    if abs(difference) <= green or (one_sided and difference > 0):
        return "bien", difference, min(abs(difference) / green, 1.0)
    if abs(difference) <= red:
        return "a mejorar", difference, abs(difference) / green
    return "mal", difference, abs(difference) / green


def get_points(z: float) -> float:
    # 1 point inside the green tolerance (z <= 1). Outside, the further from the reference, the fewer points
    return float(np.clip(1 - config.POINTS_LOSS * (z - 1), config.MIN_POINTS, 1))


def compare(measures: dict, reference: dict, cm_per_unit: float = None) -> List:
    """cm_per_unit - centimetres of one height of the player, to write the position differences in cm"""
    keys = [(position, name) for position in config.POSITIONS for name in config.MEASURES[position]]
    keys += [("", name) for name in config.GLOBAL_MEASURES]
    rows = []
    for position, name in keys:
        key = f"{position}.{name}" if position else name
        if key not in reference["measures"]:
            continue
        label, kind, unit, higher, lower = MEASURE_INFO[name]
        if key not in measures:
            # Not seen in this swing (the club head out of the image, for example): it is not compared
            rows.append({"position": position, "name": name, "label": label, "level": "no visible", "z": 0.0, "text": ""})
            continue
        mean, std = reference["measures"][key]
        level, difference, z = evaluate(measures[key], mean, std, kind, name in config.FASTER_IS_FINE)
        weight = config.POSITION_WEIGHTS.get(position, 1) * config.MEASURE_WEIGHTS[name]

        # Text for the player, for example "8 cm más bajas"
        amount = abs(difference)
        if kind == "position":
            amount, unit = (amount * cm_per_unit, "cm") if cm_per_unit is not None else (amount * 100, "% de la altura")
        text = f"{amount:.1f} {unit} {higher if difference > 0 else lower}"
        if name == "tempo":
            text = f"{measures[key]:.1f} frente a {mean:.1f}, {higher if difference > 0 else lower}"
        rows.append({"position": position, "name": name, "label": label, "value": measures[key], "mean": mean,
                     "difference": difference, "z": z, "level": level, "text": text, "weight": weight,
                     "points": get_points(z)})
    return rows


def summarise(rows: List) -> dict:
    counts = {level: sum(row["level"] == level for row in rows) for level in LEVEL_COLORS}
    # What has not been seen does not count for the score
    rated = [row for row in rows if row["level"] != "no visible"]
    total = sum(row["weight"] for row in rated)
    score = float(np.clip(10 * sum(row["weight"] * row["points"] for row in rated) / max(total, 1e-6), 0, 10))
    # Points of the score (out of 10) lost in every measure: the priorities are the ones that cost the most
    for row in rated:
        row["lost"] = 10 * row["weight"] * (1 - row["points"]) / max(total, 1e-6)
    # A measure without weight (the address) is shown, but it is not a priority
    faults = sorted([row for row in rated if row["level"] != "bien" and row["weight"] > 0], key=lambda row: row["lost"], reverse=True)
    first = next((row for row in rated if row["level"] != "bien" and row["position"] and row["weight"] > 0), None)
    return {"score": score, "passed": score >= config.PASS_SCORE, "counts": counts, "priorities": faults[:3], "first": first}


def report_lines(rows: List, summary: dict) -> List:
    # List of (line, level), so that the report can be printed or drawn with colours
    counts = summary["counts"]
    result = "aprobado" if summary["passed"] else "suspenso"
    lines = [(f"Nota: {summary['score']:.1f} / 10, {result}   ({counts['bien']} bien, {counts['a mejorar']} a mejorar, "
              f"{counts['mal']} mal, {counts['no visible']} no visible)", None)]
    position = None
    for row in rows:
        if row["position"] != position:
            position = row["position"]
            counts_for_score = config.POSITION_WEIGHTS.get(position, 1) > 0
            lines.append(((f"{position} {POSITION_NAMES[position]}" if position else "Swing completo") +
                          ("" if counts_for_score else " (no cuenta para la nota)"), None))
        detail = f" ({row['text']})" if row["level"] in ("a mejorar", "mal") else ""
        lines.append((f"   {row['label']}: {row['level']}{detail}", row["level"]))
    lines.append(("Prioridades (lo que mas nota quita)", None))
    for k, row in enumerate(summary["priorities"]):
        where = f"{row['position']} " if row["position"] else ""
        lines.append((f"   {k + 1}. {where}{row['label']}: {row['text']} (quita {row['lost']:.1f} puntos)", row["level"]))
    if summary["first"] is not None:
        row = summary["first"]
        lines.append((f"El fallo empieza en {row['position']} ({row['label']}: {row['text']})", row["level"]))
    return lines


def live_lines(positions: dict, rows: List) -> List:
    """Lines of the live mode, as (line, level): the positions found until now and what is not right in the last one
    (in the whole swing, when it has finished)"""
    lines, faults = [], []
    for name in positions:
        rated = [row for row in rows if row["position"] == name and row["level"] != "no visible"]
        if not rated:
            lines.append((f"{name} {POSITION_NAMES[name]}: no visible", "no visible"))
            faults = []
            continue
        if config.POSITION_WEIGHTS[name] == 0:
            # A position that does not count for the score (the address) is as right as its worst measure
            faults = [row for row in rated if row["level"] != "bien"]
            level = "mal" if any(row["level"] == "mal" for row in faults) else "a mejorar" if faults else "bien"
        else:
            # A position is right if all its measures are, and wrong if it would fail on its own
            summary = summarise(rated)
            faults = summary["priorities"]
            level = "bien" if not faults else "a mejorar" if summary["passed"] else "mal"
        lines.append((f"{name} {POSITION_NAMES[name]}: {level}", level))
    if "P7" in positions:
        summary = summarise(rows)
        faults = summary["priorities"]
        # The speed only counts when it can be measured (a swing at real speed recorded in slow motion)
        whole = any(row["position"] == "" and row["level"] != "no visible" for row in rows)
        lines.append((f"Nota {'del swing' if whole else 'de las posiciones'}: {summary['score']:.1f} / 10", None))
    lines += [(f"   {row['position']} {row['label']}: {row['text']}", row["level"]) for row in faults]
    return lines


def print_report(rows: List, summary: dict):
    for line, level in report_lines(rows, summary):
        print(line)


def draw_report(rows: List, summary: dict, width: int = 760) -> np.array:
    lines = report_lines(rows, summary)
    # The first line is the score: it is written bigger and in bold, with the counts of the levels below it
    score, counts = lines[0][0].split("   ")
    lines = [(counts, None)] + lines[1:]
    image = np.full((66 + 24 * len(lines), width, 3), 30, np.uint8)
    draw_text(image, score, (12, 40), (255, 255, 255), 0.9, 2)
    for k, (line, level) in enumerate(lines):
        color = LEVEL_COLORS[level] if level is not None else (255, 255, 255)
        draw_text(image, line, (12, 70 + 24 * k), color, 0.55, 1)
    return image


def draw_ghost(frame: np.array, position: str, swing: dict, reference: dict, rows: List) -> np.array:
    image = frame.copy()
    # The reference is scaled to the size of the player and moved so that both club heads at address coincide
    scale = swing["height"] / reference["height"]
    M = np.float32([[scale, 0, swing["origin"][0] - scale * reference["origin"][0]],
                    [0, scale, swing["origin"][1] - scale * reference["origin"][1]]])
    if reference["masks"].get(position) is not None:
        mask = cv2.warpAffine(reference["masks"][position], M, image.shape[1::-1], flags=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ghost = image.copy()
        cv2.drawContours(ghost, contours, -1, (255, 255, 255), -1)
        cv2.addWeighted(ghost, 0.45, image, 0.55, 0, dst=image)
        cv2.drawContours(image, contours, -1, (255, 255, 255), 1, cv2.LINE_AA)
    # Club of the reference, if its club head was seen in this position
    points = reference["points"].get(position)
    if points is not None and not np.isnan(points["club"]).any():
        hands, club = cv2.transform(np.float32([points["hands"], points["club"]]).reshape(-1, 1, 2), M).reshape(-1, 2)
        cv2.line(image, (int(hands[0]), int(hands[1])), (int(club[0]), int(club[1])), (255, 255, 255), 2, cv2.LINE_AA)

    draw_text(image, f"{position} {POSITION_NAMES[position]}", (10, 30), (255, 255, 255), 0.7)
    draw_text(image, "blanco = referencia", (10, 52), (255, 255, 255), 0.5, 1)
    lines = [row for row in rows if row["position"] == position]
    for k, row in enumerate(lines):
        detail = f" ({row['text']})" if row["level"] in ("a mejorar", "mal") else ""
        draw_text(image, f"{row['label']}: {row['level']}{detail}", (10, 76 + 22 * k), LEVEL_COLORS[row["level"]], 0.5, 1)
    return image


def make_strobe(images: dict, background: np.array) -> np.array:
    strobe = background.copy()
    for name in config.POSITIONS:
        if name not in images:
            continue
        frame, foreground, silhouette = images[name]
        # The foreground mask is used because it also contains the club
        mask = cv2.dilate(foreground, np.ones((3, 3), np.uint8))
        strobe[mask > 0] = frame[mask > 0]
    return strobe


def get_speed_curve(swing: dict, positions: dict) -> dict:
    # Time in ms, 0 = impact
    t = swing["t"]
    first, p7 = positions["P1"], positions["P7"]
    last = min(int(np.searchsorted(t, t[p7] + 0.1)), len(t) - 1)
    unit = swing["mm_per_px"] / 1000 if swing["mm_per_px"] is not None else 1 / swing["height"]
    return {"t": ((t[first:last + 1] - t[p7]) * 1000).tolist(),
            "club": (swing["club_speed"][first:last + 1] * unit).tolist(),
            "hands": (swing["hands_speed"][first:last + 1] * unit).tolist(),
            "positions": {name: float((t[i] - t[p7]) * 1000) for name, i in positions.items() if i is not None}}


def plot_speed(swing: dict, positions: dict, reference: dict, save_path: str = None, show: bool = True):
    """Speed of the club head and of the hands in the downswing, which is where the speeds of the swing are measured"""
    curve = get_speed_curve(swing, positions)
    start, end = curve["positions"]["P4"] - 50, curve["positions"]["P7"] + 30   # [ms] from the top to just after the impact

    def get_part(data: dict) -> tuple:
        t = np.array(data["t"])
        keep = (t >= start) & (t <= end)
        return t[keep], np.array(data["club"])[keep], np.array(data["hands"])[keep]

    plt.figure(figsize=(10, 4))
    t, club, hands = get_part(curve)
    plt.plot(t, club, color="tab:blue", label="Palo (jugador)")
    plt.plot(t, hands, color="tab:orange", label="Manos (jugador)")
    if reference is not None:
        t, club, hands = get_part(reference["curve"])
        plt.plot(t, club, "--", color="tab:blue", alpha=0.6, label="Palo (referencia)")
        plt.plot(t, hands, "--", color="tab:orange", alpha=0.6, label="Manos (referencia)")
    for name, time_ms in curve["positions"].items():
        if start <= time_ms <= end:
            plt.axvline(time_ms, color="gray", linestyle=":")
            plt.text(time_ms, plt.ylim()[1] * 0.95, name, ha="center")
    plt.xlim(start, end)
    plt.xlabel("Tiempo respecto al impacto [ms]")
    plt.ylabel("Velocidad [m/s]" if swing["mm_per_px"] is not None else "Velocidad [alturas/s]")
    plt.title("Velocidad del palo y de las manos en la bajada")
    plt.legend(loc="center left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close()


def save_results(folder: str, swing: dict, positions: dict, reference: dict, rows: List, summary: dict) -> dict:
    os.makedirs(folder, exist_ok=True)
    images = get_position_images(swing, positions)
    outputs = {"report": draw_report(rows, summary)}
    for name, (frame, foreground, silhouette) in images.items():
        outputs[name] = draw_ghost(frame, name, swing, reference, rows)
    # Player on the left, reference on the right (resized to the same height)
    strobe = make_strobe(images, swing["background"])
    reference_strobe = cv2.resize(reference["strobe"], (int(reference["strobe"].shape[1] * strobe.shape[0] / reference["strobe"].shape[0]), strobe.shape[0]))
    outputs["strobe"] = np.hstack([draw_text(strobe, "Jugador", (10, 30)), draw_text(reference_strobe, "Referencia", (10, 30))])
    for name, image in outputs.items():
        cv2.imwrite(os.path.join(folder, f"{name}.png"), image)
    plot_speed(swing, positions, reference, os.path.join(folder, "speed.png"), show=False)
    with open(os.path.join(folder, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(line for line, level in report_lines(rows, summary)))
    return outputs
