import os
import sys
import time
from typing import List
import cv2
import numpy as np

import config
from utils import draw_text, fit_frame
from calibration import load_calibration, prepare_frame, get_scale
from security import detect_card, draw_detection, SequenceDecoder
from swing import SwingTracker, LivePositions, build_background, get_background, detect_positions, compute_measures, get_tracking_quality
from swing import get_club_speeds
from comparison import load_reference, compare, summarise, print_report, save_results, live_lines, LEVEL_COLORS, POSITION_NAMES
from comparison import load_live_reference, save_live_reference, get_live_reference

WINDOW = "SwingVision - 'q' para salir"
RECORD_SIZE = (960, 540)   # size of the video saved with --record
RESULT_HEIGHT = 900        # maximum height of the window when it shows the results
RESULT_FRAMES = 90         # frames of every image of the results in the saved video (3 seconds)
PANEL_WIDTH = 620          # width of the panel with the results of the live mode


def open_source(source):
    if isinstance(source, int):
        # Use CAP_DSHOW for Windows to avoid warning messages
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_SIZE[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_SIZE[1])
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Could not open the source ({source}).")
        return None
    return cap


class FPSCounter:

    def __init__(self):
        self.previous = time.time()
        self.fps = 0

    def draw(self, frame: np.array) -> np.array:
        now = time.time()
        self.fps = 0.9 * self.fps + 0.1 / max(now - self.previous, 1e-6)
        self.previous = now
        return draw_text(frame, f"FPS: {self.fps:.0f}", (10, 30), (0, 255, 0), 0.8)


def run_security(source, calib: dict, fps_counter: FPSCounter, out=None):
    cap = open_source(source)
    if cap is None:
        return None
    live = isinstance(source, int)
    decoder = SequenceDecoder()
    user = None
    i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = prepare_frame(frame, calib)
        shape, polygon = detect_card(frame)
        # Live: real time. Video file: time of the frame (30 fps)
        decoder.update(shape, time.time() if live else i / 30)
        i += 1

        draw_detection(frame, shape, polygon)
        decoder.draw(frame)
        draw_text(frame, "Muestra las 4 tarjetas de tu codigo ('r' = borrar)", (10, frame.shape[0] - 15), scale=0.5, thickness=1)
        fps_counter.draw(frame)
        cv2.imshow(WINDOW, frame)
        if out is not None:
            out.write(fit_frame(frame, RECORD_SIZE))
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        if key == ord('r'):
            decoder.reset()
        if decoder.state == "granted":
            user = decoder.user
            # The message stays one second on the screen (and in the saved video)
            if out is not None and live:
                for _ in range(30):
                    out.write(fit_frame(frame, RECORD_SIZE))
            cv2.waitKey(1000 if live else 1)
            break
    cap.release()
    return user


def show_result(image: np.array, out=None):
    # The window takes the shape of the image, so that the image is not deformed
    scale = min(1, RESULT_HEIGHT / image.shape[0])
    cv2.resizeWindow(WINDOW, int(image.shape[1] * scale), int(image.shape[0] * scale))
    cv2.imshow(WINDOW, image)
    if out is not None:
        for _ in range(RESULT_FRAMES):
            out.write(fit_frame(image, RECORD_SIZE))


def analyse(tracker: SwingTracker, reference: dict, folder: str, show: bool = True, out=None):
    swing = tracker.get_swing()
    positions = detect_positions(swing)
    if positions is None:
        print("No se ha detectado un swing")
        return False
    measures = compute_measures(swing, positions)
    quality = get_tracking_quality(swing, positions)
    print("Frames:", positions, "| markers seen [%]:", {name: round(value) for name, value in quality.items()})

    cm_per_unit = swing["height"] * swing["mm_per_px"] / 10 if swing["mm_per_px"] is not None else None
    rows = compare(measures, reference, cm_per_unit)
    summary = summarise(rows)
    print_report(rows, summary)
    outputs = save_results(folder, swing, positions, reference, rows, summary)
    print(f"Results saved in {folder}")
    if show:
        # One image after another: any key for the next one
        for name in [name for name in ["report"] + config.POSITIONS + ["strobe"] if name in outputs]:
            show_result(outputs[name], out)
            if cv2.waitKey(0) & 0xFF in (ord('q'), 27):
                break
        show_result(cv2.imread(os.path.join(folder, "speed.png")), out)
        cv2.waitKey(0)
    return True


def draw_panel(frame: np.array, lines: List) -> np.array:
    """Returns the frame with a panel on its right with the lines, given as (line, colour)"""
    panel = np.full((frame.shape[0], PANEL_WIDTH, 3), 30, np.uint8)
    for k, (line, color) in enumerate(lines):
        # The score is written bigger and in bold
        bold = line.startswith("Nota")
        draw_text(panel, line, (12, 32 + 26 * k), color, 0.7 if bold else 0.5, 2 if bold else 1)
    return np.hstack([frame, panel])


def get_downswing_speed(tracker: SwingTracker, positions: dict, stretch: float) -> tuple:
    """Maximum speed of the club head in the downswing [m/s] and the frames it is measured over. From the top to the
    impact (to the last frame, if the impact was not seen). (None, 0) if the marker of the club was not seen"""
    speeds, frames = get_club_speeds(tracker, stretch)
    top, end = positions["P4"], positions["P7"] if positions["P7"] is not None else len(speeds) - 1
    if np.all(np.isnan(speeds[top:end + 1])):
        return None, 0
    fastest = top + int(np.nanargmax(speeds[top:end + 1]))
    return float(speeds[fastest]), frames[fastest]


def get_speed_line(tracker: SwingTracker, positions: dict, stretch: float) -> str:
    """Line with the speed of the club head: the one it has now and, when the swing has finished, the maximum of the downswing"""
    if "P7" not in positions:
        speed = get_club_speeds(tracker, stretch)[0][-1]
        return f"Velocidad del palo: {speed:.1f} m/s" if not np.isnan(speed) else "Velocidad del palo: no se ve"
    speed, frames = get_downswing_speed(tracker, positions, stretch)
    if speed is None:
        return "Palo en la bajada: no se ve"
    line = f"Palo en la bajada: hasta {speed:.1f} m/s"
    if frames > config.LIVE_SPEED_FRAMES:
        # The marker was lost for some frames (blurred): the speed is the mean of that stretch
        return line + " (media en el tramo que no se ve)"
    if positions["P7"] is None:
        return line + " (no se ve en el impacto)"
    top, end = positions["P4"], positions["P7"]
    return line + f" en {(tracker.data['t'][end] - tracker.data['t'][top]) / stretch:.2f} s"


def run_live(source, calib: dict, reference: dict, user: str, fps_counter: FPSCounter, out=None):
    """Real time: the positions of a slow swing are found and compared with the reference while the player moves"""
    cap = open_source(source)
    if cap is None:
        return
    live = isinstance(source, int)
    fps = 30 if live else cap.get(cv2.CAP_PROP_FPS)
    # A video saved with the slow-motion effect has its time stretched: the speeds are given in real time
    stretch = 1 if live else config.TIME_STRETCH.get(os.path.basename(str(source)), 1)
    n_background = int(config.BACKGROUND_SECONDS * fps)
    user_folder = os.path.join(config.RESULTS_PATH, user)
    os.makedirs(user_folder, exist_ok=True)
    n_swings = len([name for name in os.listdir(user_folder) if name.startswith("live_")])
    white, yellow = (255, 255, 255), (0, 255, 255)

    tracker = None
    background_frames = None if live else []   # frames being collected for the background (a video begins with the empty scene)
    positions = LivePositions()
    live_swings = load_live_reference()   # slow swings saved as the reference of the live mode
    measures, rows = {}, []
    raw = None                 # video with the frames of the camera as they arrive, to repeat a session afterwards
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Live: real time. Video file: time written in the file
        t = time.time() if live else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        frame = prepare_frame(frame, calib)
        if live and config.LIVE_RAW_VIDEO:
            if raw is None:
                raw = cv2.VideoWriter(os.path.join(user_folder, "directo.avi"), cv2.VideoWriter_fourcc(*'XVID'), 12, frame.shape[1::-1])
            raw.write(frame)

        # The swings are rated against slow swings saved here, with this camera. Until there are enough of them, the
        # positions are only shown as they are found
        rated = len(live_swings) >= config.LIVE_REFERENCE_SWINGS
        lines = [(f"DIRECTO - {user}", white)]
        if rated:
            lines.append((f"Referencia: swings lentos guardados en directo ({len(live_swings)})", white))
        else:
            lines.append((f"Sin referencia: guarda swings con 'g' (hay {len(live_swings)} de {config.LIVE_REFERENCE_SWINGS})", yellow))
        found = None
        if background_frames is not None:
            background_frames.append(frame.copy())
            lines.append(("Capturando el fondo: escena vacia", yellow))
            if len(background_frames) >= n_background:
                tracker = SwingTracker(build_background(background_frames), None, fps, config.LIVE_MARKERS, everywhere=True)
                background_frames = None
        elif tracker is None:
            lines.append(("Deja la escena vacia y pulsa 'b'", yellow))
        else:
            # When the swing has finished nothing else is followed, until the next one
            if "P7" not in positions.positions:
                tracker.update(frame, t)
                tracker.draw(frame)
                found = positions.update(tracker)
            # Until the club goes up (P2) the three stickers have to be seen. If one is lost, the address was found
            # when the player was not ready yet (walking in, or with a sticker hidden), so it is searched again
            if "P2" not in positions.positions and tracker.address is not None and \
                    not all(marker.is_followed() for marker in tracker.markers.values()):
                tracker.clear()
                positions.reset()
            if found is not None:
                # The positions found until now are compared with the reference, with the same measures as a recorded swing
                measures = positions.get_measures(tracker)
                if found == "P7" and stretch > 1 and config.LIVE_MARKER_DISTANCE is not None and not positions.too_fast:
                    # A video recorded in slow motion shows the swing at its real speed: the speed of the club head
                    # also counts for the score, as in the analysis of a recorded swing
                    speed = get_downswing_speed(tracker, positions.positions, stretch)[0]
                    if speed is not None:
                        measures["club_speed"] = speed
                if rated:
                    # The measures of the whole swing (the speed) are compared when it has finished
                    rows = [row for row in compare(measures, get_live_reference(reference, live_swings))
                            if row["position"] in positions.positions or (row["position"] == "" and found == "P7")]

            show_speed = config.LIVE_MARKER_DISTANCE is not None and "P1" in positions.positions and not positions.too_fast
            if tracker.address is None:
                lines.append(("Colocate en el address: se buscan las tres pegatinas", yellow))
                lines.append((f"Pegatinas que se ven ahora: {tracker.n_blobs}", yellow))
            elif "P1" not in positions.positions:
                lines.append(("Quieto en el address", yellow))
            elif positions.too_fast:
                lines.append(("DEMASIADO RAPIDO para la camara: repite mas despacio ('r')", LEVEL_COLORS["mal"]))
            elif "P7" in positions.positions:
                lines.append(("Swing terminado", yellow))
            elif rated and all(row["level"] == "bien" for row in rows if row["position"] == "P1"):
                # The address does not count for the score: when it is like the one of the reference, the swing can start
                lines.append(("Address correcto: empieza el swing despacio", LEVEL_COLORS["bien"]))
            else:
                lines.append(("Haz el swing despacio", yellow))
            if tracker.address is not None and "P7" not in positions.positions:
                angle, hands = tracker.data["angle"][-1], tracker.data["glove"][-1]
                nose, club = tracker.address["nose"]["centre"], tracker.address["club"]["centre"]
                if not np.isnan(angle) and not np.isnan(hands[0]):
                    lines.append((f"Palo: {angle:.0f} grados   Manos: {100 * (club[1] - hands[1]) / (club[1] - nose[1]):.0f} % de la altura", white))
                if show_speed:
                    lines.append((get_speed_line(tracker, positions.positions, stretch), white))
            if rated and not positions.too_fast:
                lines += [(line, LEVEL_COLORS[level] if level is not None else white) for line, level in live_lines(positions.positions, rows)]
            else:
                lines += [(f"{name} {POSITION_NAMES[name]}: {'encontrada' if i is not None else 'no visible'}", white)
                          for name, i in positions.positions.items()]
            if show_speed and "P7" in positions.positions:
                lines.append((get_speed_line(tracker, positions.positions, stretch), white))
            # Few frames per second: if the player moves fast, the stickers and the club are lost
            if "P1" in positions.positions and "P7" not in positions.positions and positions.lost > config.LIVE_MAX_LOST:
                lines.append(("MAS DESPACIO: no se ve el palo", LEVEL_COLORS["mal"]))
        lines.append(("'b' = fondo, 'r' = repetir, 'q' = terminar", white))
        lines.append(("'g' = guardar el swing en la referencia, 'x' = borrarla", white))

        fps_counter.draw(frame)
        view = draw_panel(frame, lines)
        cv2.imshow(WINDOW, view)
        if out is not None:
            out.write(fit_frame(view, RECORD_SIZE))
        if found == "P7" and not positions.too_fast:
            n_swings += 1
            cv2.imwrite(os.path.join(user_folder, f"live_{n_swings:03d}.png"), view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        if key == ord('b'):
            tracker, background_frames = None, []
        saved = key == ord('g') and "P7" in positions.positions and not positions.too_fast
        if saved:
            # The swing that has just finished becomes part of the reference of the live mode
            live_swings.append(measures)
            save_live_reference(live_swings)
        if key == ord('x'):
            live_swings = []
            save_live_reference(live_swings)
        if key in (ord('b'), ord('r')) or saved:
            # New swing: the address is searched again
            positions.reset()
            rows = []
            if tracker is not None:
                tracker.clear()
    cap.release()
    if raw is not None:
        raw.release()


def run_swing(videopath: str, calib: dict, reference: dict, user: str, fps_counter: FPSCounter, out=None, show_results: bool = True):
    """Complete analysis of a swing recorded in slow motion, with the speeds and the tempo"""
    cap = open_source(videopath)
    if cap is None:
        return
    # A video saved with the slow-motion effect has its time stretched: the real time is recovered
    stretch = config.TIME_STRETCH.get(os.path.basename(videopath), 1)
    fps = cap.get(cv2.CAP_PROP_FPS) * stretch
    window = config.SWING_WINDOW
    n_background = int(config.BACKGROUND_SECONDS * fps)
    user_folder = os.path.join(config.RESULTS_PATH, user)
    os.makedirs(user_folder, exist_ok=True)
    n_swings = len([name for name in os.listdir(user_folder) if name.startswith("swing_")])

    tracker = None
    background_frames = None   # frames being collected for the background (None = not collecting)
    if config.EMPTY_VIDEO is not None:
        background = get_background(videopath, calib)
        tracker = SwingTracker(background, get_scale(calib, background.shape[1]), fps, config.PLAYER_MARKERS)
    else:
        background_frames = []   # the video begins with the empty scene
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Time written in the file (the iPhone drops frames in slow motion)
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if window is not None and t < window[0]:
            continue
        if window is not None and t > window[1]:
            break
        frame = prepare_frame(frame, calib)

        if background_frames is not None:
            background_frames.append(frame.copy())
            draw_text(frame, "Capturando el fondo: escena vacia", (10, 60), (0, 255, 255), 0.8)
            if len(background_frames) >= n_background:
                tracker = SwingTracker(build_background(background_frames), get_scale(calib, frame.shape[1]), fps, config.PLAYER_MARKERS)
                background_frames = None
        else:
            tracker.update(frame, t / stretch)
            tracker.draw(frame)

        fps_counter.draw(frame)
        cv2.imshow(WINDOW, frame)
        if out is not None:
            out.write(fit_frame(frame, RECORD_SIZE))
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
    cap.release()

    # The swing is analysed when the video ends
    if tracker is not None:
        analyse(tracker, reference, os.path.join(user_folder, f"swing_{n_swings + 1:03d}"), show_results, out)


def main(live_source=config.CAMERA_INDEX, swing_video: str = config.SWING_VIDEO, security_source=config.CAMERA_INDEX,
         record: str = config.RECORD_FILE, show_results: bool = True):
    calib = load_calibration()
    reference = load_reference()
    if reference is None:
        return
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)  # resizable window
    fps_counter = FPSCounter()

    out = None
    if record is not None:
        out = cv2.VideoWriter(record, cv2.VideoWriter_fourcc(*'XVID'), 30, RECORD_SIZE)

    try:
        # 1. Security  2. Slow swing in real time (optional)  3. Complete analysis of a swing recorded in slow motion
        user = run_security(security_source, calib, fps_counter, out)
        if user is not None:
            print(f"Access granted: {user}")
            if config.LIVE_MODE:
                run_live(live_source, calib, reference, user, fps_counter, out)
            if swing_video is not None:
                run_swing(swing_video, calib, reference, user, fps_counter, out, show_results)
    except KeyboardInterrupt:
        pass
    finally:
        if out is not None:
            out.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # Live camera by default. The recorded swing of the last part is the one written in config.SWING_VIDEO.
    # "python main.py demo.avi" saves the whole session in that video (for the demo)
    main(live_source=config.LIVE_VIDEO if config.LIVE_VIDEO is not None else config.CAMERA_INDEX,
         security_source=config.SECURITY_VIDEO if config.SECURITY_VIDEO is not None else config.CAMERA_INDEX,
         record=sys.argv[1] if len(sys.argv) > 1 else config.RECORD_FILE)
