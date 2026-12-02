import os
import time
import cv2
import numpy as np
from typing import List

import config
from calibration import prepare_frame, get_scale
from utils import draw_text


def build_background(frames: List) -> np.array:
    # The median of several frames removes the noise, the flicker of the lamps and whatever moves in front of the camera
    background = np.median(np.stack(frames), axis=0).astype(np.uint8)
    return cv2.GaussianBlur(background, (5, 5), 0)


def read_frames(videopath: str, calib: dict, count: int) -> List:
    """Returns count frames spread over the whole video"""
    cap = cv2.VideoCapture(videopath)
    step = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // count)
    frames = []
    i = 0
    while cap.grab():
        if i % step == 0:
            frames.append(prepare_frame(cap.retrieve()[1], calib))
        i += 1
    cap.release()
    return frames


def get_background(videopath: str, calib: dict) -> np.array:
    """Background of a recorded video. It is saved in results/backgrounds, so it is only computed the first time"""
    path = os.path.join(config.RESULTS_PATH, "backgrounds", os.path.splitext(os.path.basename(videopath))[0] + ".png")
    if os.path.exists(path):
        return cv2.imread(path)
    # Median of the whole video: what moves disappears and what is still stays, even if it was not there
    # when the empty scene was recorded (a bag that has been moved, for example)
    background = build_background(read_frames(videopath, calib, config.BACKGROUND_FRAMES))
    # The player is in the same place most of the video, so there the median would be the player:
    # that zone is taken from the video of the empty scene
    empty = build_background(read_frames(config.EMPTY_VIDEO, calib, config.BACKGROUND_FRAMES))
    height, width = background.shape[:2]
    x0, y0, x1, y1 = config.PLAYER_ZONE
    x0, y0, x1, y1 = int(x0 * width), int(y0 * height), int(x1 * width), int(y1 * height)
    # The two videos may not have the same exposure: the empty scene is given the brightness of this video,
    # measured where the two of them show the background (outside the zone of the player)
    outside = np.ones((height, width), bool)
    outside[y0:y1, x0:x1] = False
    gain = np.median((background[outside].astype(np.float32) + 1) / (empty[outside].astype(np.float32) + 1), axis=0)
    empty = np.clip(empty * gain, 0, 255).astype(np.uint8)
    background[y0:y1, x0:x1] = empty[y0:y1, x0:x1]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, background)
    return background


def correct_flicker(blurred: np.array, background: np.array) -> np.array:
    # In slow motion the lamps flicker, and the camera reads the image line by line (rolling shutter), so every frame
    # has brighter and darker bands along the long side of the image. The background is multiplied by the gain of
    # every band: the median of frame / background (the player covers less than half of a band, so he does not count)
    ratio = (blurred.astype(np.float32) + 1) / (background.astype(np.float32) + 1)
    if blurred.shape[0] > blurred.shape[1]:
        gain = np.median(ratio[::4], axis=0, keepdims=True)       # vertical video: one gain per column
    else:
        gain = np.median(ratio[:, ::4], axis=1, keepdims=True)    # horizontal video: one gain per row
    return np.clip(background * gain, 0, 255).astype(np.uint8)


def get_extreme(image: np.array, operation) -> np.array:
    # Largest (cv2.max) or smallest (cv2.min) of the three channels of every pixel
    b, g, r = cv2.split(image)
    return operation(operation(b, g), r)


def segment_player(frame: np.array, background: np.array, shadows: bool = True):
    """shadows - the pixels that look like a shadow of the background are removed (outdoors, with a hard light). It is
    not done indoors with a soft light: there, light clothes in front of a white wall are a little darker than the wall
    and have its colour, exactly as a shadow, and the whole body would be removed"""
    blurred = cv2.GaussianBlur(frame, (5, 5), 0)
    if config.FLICKER_CORRECTION:
        background = correct_flicker(blurred, background)
    # Difference with the empty scene: the largest of the three channels, so a colour change is enough
    diff = get_extreme(cv2.absdiff(blurred, background), cv2.max)
    # The flicker correction is not exact, and its error grows with the brightness: a bright surface needs a larger difference
    limit = cv2.addWeighted(get_extreme(background, cv2.max), config.FLICKER_MARGIN, diff, 0, config.DIFF_THRESHOLD)
    foreground = cv2.compare(diff, limit, cv2.CMP_GT)

    # Shadows: a shadow makes the background darker without changing its colour, so the three channels go down
    # by a similar factor. Those pixels are not part of the player
    ratio = cv2.divide(blurred, background, scale=1, dtype=cv2.CV_32F)
    highest, lowest = get_extreme(ratio, cv2.max), get_extreme(ratio, cv2.min)
    shadow = cv2.inRange(lowest, config.SHADOW_MIN_RATIO, 1) & cv2.inRange(highest, 0, 1) & \
        cv2.inRange(highest - lowest, 0, config.SHADOW_TOLERANCE)
    if shadows:
        foreground = cv2.bitwise_and(foreground, cv2.bitwise_not(shadow))

    # Opening removes small blobs and the club (it is thinner than the kernel), closing fills the holes inside the body
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config.OPEN_SIZE, config.OPEN_SIZE))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config.CLOSE_SIZE, config.CLOSE_SIZE))
    mask = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, open_kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)

    # The player is the largest region
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    if len(contours) == 0 or cv2.contourArea(contours[0]) < config.MIN_PLAYER_AREA * mask.size:
        return foreground, None
    # Clothes of the colour of the background split the body in two: another large region just above or below
    # the largest one is also the player
    x, y, w, h = cv2.boundingRect(contours[0])
    parts = [contours[0]]
    for contour in contours[1:]:
        px, py, pw, ph = cv2.boundingRect(contour)
        overlap = min(x + w, px + pw) - max(x, px)
        gap = max(py - (y + h), y - (py + ph))
        if cv2.contourArea(contour) > config.MIN_PART_AREA * cv2.contourArea(contours[0]) and overlap > 0.5 * min(w, pw) \
                and gap < config.MAX_PART_GAP:
            parts.append(contour)
    silhouette = np.zeros_like(mask)
    cv2.drawContours(silhouette, parts, -1, 255, -1)
    return foreground, silhouette


def get_silhouette_pose(silhouette: np.array):
    # Centre of the silhouette and tilt of its main axis from the vertical [degrees, positive = leaning right]
    m = cv2.moments(silhouette, binaryImage=True)
    centre = (m["m10"] / m["m00"], m["m01"] / m["m00"])
    # Orientation of the main axis from the central moments
    angle = 0.5 * np.degrees(np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"]))
    tilt = angle - 90 if angle > 0 else angle + 90
    return centre, tilt


def find_blobs(hsv: np.array, search: np.array, color_range: tuple) -> List[dict]:
    """Regions of a colour inside the search mask: centre, area and bounding box of each one"""
    mask = cv2.bitwise_and(cv2.inRange(hsv, *color_range), search)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blobs = []
    for contour in contours:
        m = cv2.moments(contour)
        if m["m00"] >= config.MIN_MARKER_AREA:
            blobs.append({"centre": (m["m10"] / m["m00"], m["m01"] / m["m00"]), "area": m["m00"], "box": cv2.boundingRect(contour)})
    return blobs


def merge_blobs(blobs: List[dict]) -> dict:
    """One blob with all the pieces of a marker that is seen in several parts"""
    area = sum(blob["area"] for blob in blobs)
    centre = tuple(sum(blob["centre"][k] * blob["area"] for blob in blobs) / area for k in (0, 1))
    x0, y0 = min(blob["box"][0] for blob in blobs), min(blob["box"][1] for blob in blobs)
    x1 = max(blob["box"][0] + blob["box"][2] for blob in blobs)
    y1 = max(blob["box"][1] + blob["box"][3] for blob in blobs)
    return {"centre": centre, "area": area, "box": (x0, y0, x1 - x0, y1 - y0)}


def join_blobs(blobs: List[dict], distance: float) -> List[dict]:
    """Blobs that are close together are pieces of the same marker (the frame of the glasses is seen in several
    pieces): every group, around its largest blob, becomes one blob"""
    groups = []
    for blob in sorted(blobs, key=lambda blob: blob["area"], reverse=True):
        near = [group for group in groups if get_distance(blob["centre"], group[0]["centre"]) < distance]
        if near:
            near[0].append(blob)
        else:
            groups.append([blob])
    return [merge_blobs(group) for group in groups]


def get_distance(a: tuple, b: tuple) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


class MarkerTracker:

    def __init__(self, name: str):
        self.name = name
        # Same filter as in Lab 5: state (x, y, vx, vy), measurement (x, y), constant velocity
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        self.kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * config.KALMAN_PROCESS_NOISE
        self.lost = config.MAX_LOST_FRAMES + 1   # consecutive frames without detection
        self.position = None     # (x, y) of the marker: measured, or predicted when it is not seen
        self.seen = None         # (x, y) where the marker was detected for the last time
        self.box = None          # bounding box (x, y, w, h) of the detection
        self.detected = False

    def is_followed(self) -> bool:
        # A marker lost for too long is not where the filter predicts any more: it has to be found again
        return self.lost <= config.MAX_LOST_FRAMES

    def predict(self, steps: int):
        """steps - frames since the last update (the iPhone drops frames in slow motion, so it is not always 1)"""
        self.kf.transitionMatrix[0, 2] = self.kf.transitionMatrix[1, 3] = steps
        prediction = self.kf.predict()[:2].ravel()
        self.position = (float(prediction[0]), float(prediction[1]))

    def update(self, blob: dict):
        if blob is None:
            self.box, self.detected = None, False
            self.lost += 1
            return
        if self.is_followed():
            self.kf.correct(np.array(blob["centre"], np.float32).reshape(2, 1))
        else:
            # Found (again): the filter starts there, with no velocity
            self.kf.statePost = np.array([[blob["centre"][0]], [blob["centre"][1]], [0], [0]], np.float32)
            self.kf.errorCovPost = np.eye(4, dtype=np.float32)
        self.position, self.box, self.detected, self.lost = blob["centre"], blob["box"], True, 0
        self.seen = blob["centre"]

    def restart(self):
        """The marker is not where the filter says: the next detection starts the filter again"""
        self.lost = config.MAX_LOST_FRAMES + 1


def get_angle(hands: tuple, point: tuple) -> float:
    # Angle of the line from the hands to a point [degrees]. The y axis of the image points down
    return float(np.degrees(np.arctan2(hands[1] - point[1], point[0] - hands[0])))


def find_shaft(gray: np.array, search: np.array, silhouette: np.array, hands: tuple):
    """Angle of the shaft seen from the hands. It is used when the club head is not seen (out of the image)"""
    # Edges of something that has changed with respect to the background and is not the body
    edges = cv2.bitwise_and(cv2.Canny(gray, config.CANNY_LOW, config.CANNY_HIGH), search)
    if silhouette is not None:
        edges = cv2.bitwise_and(edges, cv2.bitwise_not(silhouette))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, config.HOUGH_THRESHOLD, minLineLength=config.MIN_SHAFT_LENGTH,
                            maxLineGap=config.HOUGH_MAX_GAP)
    if lines is None:
        return None, None

    # The shaft is the longest segment whose line passes through the hands and that starts near them
    best_segment, best_length = None, 0
    for xa, ya, xb, yb in lines.reshape(-1, 4):
        length = np.hypot(xb - xa, yb - ya)
        distance = abs((xb - xa) * (ya - hands[1]) - (xa - hands[0]) * (yb - ya)) / length
        ends = sorted([(xa, ya), (xb, yb)], key=lambda end: np.hypot(end[0] - hands[0], end[1] - hands[1]))
        near = np.hypot(ends[0][0] - hands[0], ends[0][1] - hands[1])
        if distance < config.MAX_HANDS_DISTANCE and near < 2 * config.MIN_SHAFT_LENGTH and length > best_length:
            best_segment, best_length = (*ends[0], *ends[1]), length
    if best_segment is None:
        return None, None
    return get_angle(hands, best_segment[2:]), best_segment


class SwingTracker:
    KEYS = ["t", "nose", "glove", "club", "detected", "angle", "centre", "tilt", "jpg"]

    def __init__(self, background: np.array, mm_per_px: float = None, fps: float = 30, markers: dict = config.MARKERS,
                 everywhere: bool = False):
        self.background = background
        self.mm_per_px = mm_per_px
        self.fps = fps           # nominal frames per second of the source
        self.colors = markers    # colour range of every marker
        # everywhere = False: the markers are searched only where the image is different from the background.
        # everywhere = True (live mode): they are searched by their colour in the whole image, so that they are found
        # whatever is behind them (a pale marker in front of a white wall is hardly different from the wall). Only the
        # places where the background itself has the colour of a marker are left out
        self.free = None
        # In live mode there are few frames per second and the markers are lost often: when the hands and the club head
        # have the same colour, more care is needed not to take one for the other (find_lost)
        self.careful = everywhere and markers["glove"] == markers["club"]
        if everywhere:
            hsv = cv2.cvtColor(background, cv2.COLOR_BGR2HSV)
            used = np.zeros(background.shape[:2], np.uint8)
            for color_range in set(markers.values()):
                used = cv2.bitwise_or(used, cv2.inRange(hsv, *color_range))
            size = 2 * config.BACKGROUND_COLOR_MARGIN + 1
            self.free = cv2.bitwise_not(cv2.dilate(used, np.ones((size, size), np.uint8)))
        self.silhouette, self.segment = None, None
        self.n_blobs = 0         # regions with the colour of a sticker seen in the last frame
        self.clear()

    def clear(self):
        self.data = {key: [] for key in self.KEYS}
        self.trails = {name: [] for name in ["glove", "club"]}
        self.markers = {name: MarkerTracker(name) for name in self.colors}
        self.last_angle, self.angle_age = None, 0
        self.address = None      # where the nose, the glove and the club head were when the tracking started

    def forget(self, count: int):
        """Forgets the oldest frames"""
        for key in self.KEYS:
            del self.data[key][:count]

    def set_address(self):
        """The player has stopped at address: it is where the stickers are now"""
        for name, marker in self.markers.items():
            self.address[name]["centre"] = marker.position

    def find_address(self, blobs: dict):
        # At address the three stickers are one above the other: nose, glove and club head. The glove is the largest
        # one, so the largest blob that has another one above and another one below is searched
        for glove in sorted(blobs[self.colors["glove"]], key=lambda blob: blob["area"], reverse=True):
            above = [blob for blob in blobs[self.colors["nose"]] if blob["centre"][1] < glove["box"][1]]
            below = [blob for blob in blobs[self.colors["club"]] if blob["centre"][1] > glove["box"][1] + glove["box"][3]]
            if above and below:
                nose, club = max(above, key=lambda blob: blob["area"]), max(below, key=lambda blob: blob["area"])
                # The marker of the head can be seen in several pieces (glasses): they are one marker
                radius = config.HEAD_RADIUS * (club["centre"][1] - nose["centre"][1])
                nose = merge_blobs([blob for blob in above if get_distance(blob["centre"], nose["centre"]) <= radius])
                return {"glove": glove, "nose": nose, "club": club}
        return None

    def find_column(self, blobs: List[dict]):
        """Address with three markers of the same colour: three blobs in a column, with the hands at the usual place
        between the head and the club. Something pink that is not a marker, or a player who is still walking in,
        is not taken for the address"""
        by_area = sorted(blobs, key=lambda blob: blob["area"], reverse=True)
        # The club head is on the ground: its marker is the lowest one of the column. If there are more blobs in the
        # column (a piece of tape that the hands do not cover), the lowest one that makes a column is taken
        for club in sorted(blobs, key=lambda blob: blob["centre"][1], reverse=True):
            for nose in by_area:
                for glove in by_area:
                    height = club["centre"][1] - nose["centre"][1]
                    if height <= 0 or glove is nose or glove is club:
                        continue
                    hands = (glove["centre"][1] - nose["centre"][1]) / height
                    sideways = max(abs(glove["centre"][0] - nose["centre"][0]), abs(club["centre"][0] - nose["centre"][0]))
                    if config.ADDRESS_HANDS[0] < hands < config.ADDRESS_HANDS[1] and sideways < config.ADDRESS_COLUMN * height:
                        return {"glove": glove, "nose": nose, "club": club}
        return None

    def join_head(self, blobs: dict):
        """Joins in one blob the pieces of the marker of the head, so that a piece is never taken for the glove or
        for the club head (the three markers can have the same colour)"""
        nose, club = self.address["nose"]["centre"], self.address["club"]["centre"]
        centre = self.markers["nose"].position if self.markers["nose"].is_followed() else nose
        color = self.colors["nose"]
        near = [blob for blob in blobs[color] if get_distance(blob["centre"], centre) < config.HEAD_RADIUS * (club[1] - nose[1])]
        if len(near) > 1:
            blobs[color] = [blob for blob in blobs[color] if not any(blob is piece for piece in near)] + [merge_blobs(near)]

    def can_be(self, name: str, blob: dict, hands: tuple = None) -> bool:
        """What the body allows: with stickers of the same colour, it is what tells them apart"""
        nose, glove, club = [self.address[key]["centre"] for key in ["nose", "glove", "club"]]
        height = club[1] - nose[1]
        if name == "nose":    # the head hardly moves during the swing
            return get_distance(blob["centre"], nose) < config.MAX_HEAD_MOVE * height
        if name == "glove":   # the hands cannot go further than the arms
            return get_distance(blob["centre"], nose) < config.MAX_REACH * height
        # The club head is at the end of the club: always at a similar distance from the hands
        hands = hands if hands is not None else self.markers["glove"].position
        ratio = get_distance(blob["centre"], hands) / get_distance(glove, club)
        shortest, longest = config.LIVE_CLUB_LENGTH_RANGE if self.careful else config.CLUB_LENGTH_RANGE
        return shortest < ratio < longest

    def can_turn(self, hands: tuple, blob: dict, steps: int) -> bool:
        """The club cannot jump: since its angle was seen for the last time it can only have turned MAX_ANGLE_STEP in
        every frame. A blob in another direction is not the club head (it can be tape at the grip, or skin)"""
        if self.last_angle is None:
            return True
        turn = abs((get_angle(hands, blob["centre"]) - self.last_angle + 180) % 360 - 180)
        return turn <= min(config.MAX_ANGLE_STEP * (self.angle_age + steps), 180)

    def find_lost(self, found: dict, free: List[dict], lost: List[str], steps: int):
        """Markers that are not where the filter predicts: they are found again by what the body allows. The hands and
        the club head have the same colour, and a blob is only taken when it is clear which of the two it is"""
        glove, club = self.markers["glove"], self.markers["club"]
        if "glove" in lost and "club" in lost:
            hands = [blob for blob in free if self.can_be("glove", blob)]
            heads = [blob for blob in free if not self.can_be("glove", blob)]
            # Further than the arms can reach: it can only be the club head. Then the hands are at the other end of the club
            if heads:
                found["club"] = max(heads, key=lambda blob: blob["area"])
                hands = [blob for blob in hands if self.can_be("club", found["club"], blob["centre"])]
            elif len(hands) > 1:
                # Two blobs that can be the hands, one club apart: one is the hands and the other the club head. The
                # hands have moved less since they were seen for the last time
                pairs = [(a, b) for a in hands for b in hands if a is not b and self.can_be("club", b, a["centre"])]
                if pairs and glove.seen is not None:
                    found["glove"], found["club"] = min(pairs, key=lambda pair: get_distance(pair[0]["centre"], glove.seen))
                return
            else:
                # Only one blob where both the hands and the club head can be: it is not known which one it is, and
                # following the wrong one is worse than waiting until the other one is seen too
                return
            if hands and glove.seen is not None:
                found["glove"] = min(hands, key=lambda blob: get_distance(blob["centre"], glove.seen))
        elif "glove" in lost:
            # The club head is being followed: the hands are at the other end of the club
            where = found["club"]["centre"] if "club" in found else club.position
            hands = [blob for blob in free if self.can_be("glove", blob) and self.can_be("club", {"centre": where}, blob["centre"])]
            if hands:
                found["glove"] = min(hands, key=lambda blob: get_distance(blob["centre"], glove.seen))
        elif "club" in lost:
            where = found["glove"]["centre"] if "glove" in found else glove.position
            heads = [blob for blob in free if self.can_be("club", blob, where) and self.can_turn(where, blob, steps)]
            if heads:
                found["club"] = max(heads, key=lambda blob: blob["area"])

    def find_markers(self, blobs: dict, steps: int) -> dict:
        if self.careful:
            color = self.colors["glove"]
            blobs[color] = join_blobs(blobs[color], config.MARKER_JOIN)
        if self.address is None:
            self.address = self.find_column(blobs[self.colors["glove"]]) if self.careful else self.find_address(blobs)
            return self.address if self.address is not None else {}

        # Every marker that is being followed predicts where it should be now (Kalman)
        followed = [name for name, marker in self.markers.items() if marker.is_followed()]
        for name in followed:
            self.markers[name].predict(steps)
        self.join_head(blobs)
        length = get_distance(self.address["glove"]["centre"], self.address["club"]["centre"])
        # The closest pairs (marker, blob) are joined first, so that a blob is never given to two markers
        pairs = []
        for name in followed:
            # The hands move much less than the club head: they are searched closer than the club is long, so that
            # the blob of the club head (same colour) is never taken for the hands when these are not seen
            radius = config.SEARCH_RADIUS * steps
            if name == "glove" and self.careful:
                radius = min(radius, config.MAX_HANDS_STEP * length)
            for blob in blobs[self.colors[name]]:
                distance = get_distance(blob["centre"], self.markers[name].position)
                if distance < radius and self.can_be(name, blob):
                    pairs.append((distance, name, blob))
        found = {}
        for distance, name, blob in sorted(pairs, key=lambda pair: pair[0]):
            if name not in found and not any(blob is other for other in found.values()):
                found[name] = blob

        free = lambda name: [blob for blob in blobs[self.colors[name]] if not any(blob is other for other in found.values())]
        if not self.careful:
            # A marker lost for long (the club head when it comes back into the image) is the largest free blob of its
            # colour that can be it
            for name in self.markers:
                if name not in followed:
                    blobs_free = [blob for blob in free(name) if self.can_be(name, blob)]
                    if blobs_free:
                        found[name] = max(blobs_free, key=lambda blob: blob["area"])
            return found

        if "nose" not in followed:
            heads = [blob for blob in free("nose") if self.can_be("nose", blob)]
            if heads:
                found["nose"] = max(heads, key=lambda blob: blob["area"])
        # The "club head" is where only the hands can be, and there is a blob one club away where the hands cannot be:
        # the two markers were exchanged, and each one is given its blob
        if "club" in found and "glove" not in found and self.can_be("glove", found["club"]):
            heads = [blob for blob in free("club") if not self.can_be("glove", blob) and self.can_be("club", blob, found["club"]["centre"])]
            if heads:
                found["glove"], found["club"] = found["club"], max(heads, key=lambda blob: blob["area"])
                self.markers["glove"].restart()
                self.markers["club"].restart()
                return found
        # The hands or the club head not found near where the filter predicts (or lost for long) are searched by what
        # the body allows, and their filters start again where they are found
        lost = [name for name in ("glove", "club") if name not in found]
        self.find_lost(found, free("glove"), lost, steps)
        for name in lost:
            if name in found:
                self.markers[name].restart()
        return found

    def update(self, frame: np.array, t: float):
        steps = max(1, int(round((t - self.data["t"][-1]) * self.fps))) if self.data["t"] else 1
        foreground, silhouette = segment_player(frame, self.background, shadows=self.free is None)
        # The markers and the shaft are only searched where something has changed with respect to the background
        search = cv2.dilate(foreground, np.ones((5, 5), np.uint8))
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        where = self.free if self.free is not None else search
        blobs = {color_range: find_blobs(hsv, where, color_range) for color_range in set(self.colors.values())}
        self.n_blobs = sum(len(found) for found in blobs.values())
        found = self.find_markers(blobs, steps)
        for name, marker in self.markers.items():
            marker.update(found.get(name))
        positions = {name: marker.position for name, marker in self.markers.items()}
        detected = {name: marker.detected for name, marker in self.markers.items()}

        # Angle of the club: with the club head if it is seen, with the shaft (Hough) if it is not
        angle, segment = None, None
        self.angle_age += steps
        if detected["glove"] and detected["club"]:
            angle, segment = get_angle(positions["glove"], positions["club"]), (*positions["glove"], *positions["club"])
        elif detected["glove"]:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            angle, segment = find_shaft(gray, search, silhouette, positions["glove"])
            get_jump = lambda value: abs((value - self.last_angle + 180) % 360 - 180)
            if angle is not None and self.careful:
                # With few frames per second the club is lost for longer, and the edges of the arms are lines through
                # the hands too. A line in the direction of the chest is an arm
                nose, club = self.address["nose"]["centre"], self.address["club"]["centre"]
                chest = (positions["nose"][0], positions["nose"][1] + config.CHEST_DROP * (club[1] - nose[1]))
                if abs((angle - get_angle(positions["glove"], chest) + 90) % 180 - 90) < config.MAX_ARM_ANGLE:
                    angle, segment = None, None
                # A line has two directions: the club is in the one that continues its turn
                elif self.last_angle is not None and get_jump(angle + 180) < get_jump(angle):
                    angle, segment = (angle + 360) % 360 - 180, (*segment[2:], *segment[:2])
            # A wrong segment gives a jump of the angle that the club cannot do
            if angle is not None and self.last_angle is not None and get_jump(angle) > min(config.MAX_ANGLE_STEP * self.angle_age, 180):
                angle, segment = None, None
        if angle is not None:
            self.last_angle, self.angle_age = angle, 0
        centre, tilt = get_silhouette_pose(silhouette) if silhouette is not None else ((np.nan, np.nan), np.nan)

        nan = (np.nan, np.nan)
        self.data["t"].append(t)
        for name in self.markers:
            # A predicted position is only used to follow the marker: it is not a measurement
            self.data[name].append(positions[name] if detected[name] else nan)
        self.data["detected"].append([detected[name] for name in self.markers])
        self.data["angle"].append(angle if angle is not None else np.nan)
        self.data["centre"].append(centre)
        self.data["tilt"].append(tilt)
        # The frame is kept compressed, to show the P positions when the swing ends
        self.data["jpg"].append(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])[1])
        if len(self.data["t"]) > config.MAX_FRAMES:   # the oldest frame is forgotten
            for key in self.KEYS:
                self.data[key].pop(0)
        for name in self.trails:
            # The trajectory is only drawn between consecutive frames where the marker was seen: None marks a gap
            point = positions[name] if detected[name] else None
            if point is not None or (self.trails[name] and self.trails[name][-1] is not None):
                self.trails[name] = (self.trails[name] + [point])[-config.TRAIL_LENGTH:]
        self.silhouette, self.segment = silhouette, segment

    def draw(self, frame: np.array) -> np.array:
        if self.silhouette is not None:
            contours, _ = cv2.findContours(self.silhouette, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            tinted = frame.copy()
            cv2.drawContours(tinted, contours, -1, (0, 200, 0), -1)
            cv2.addWeighted(tinted, 0.25, frame, 0.75, 0, dst=frame)
            cv2.drawContours(frame, contours, -1, (0, 200, 0), 1)
        for name, trail in self.trails.items():
            pieces, piece = [], []
            for point in trail + [None]:
                if point is not None:
                    piece.append(point)
                    continue
                if len(piece) > 1:
                    pieces.append(np.int32(piece))
                piece = []
            cv2.polylines(frame, pieces, False, config.MARKER_COLORS[name], 1, cv2.LINE_AA)
        if self.segment is not None:
            xa, ya, xb, yb = [int(v) for v in self.segment]
            cv2.line(frame, (xa, ya), (xb, yb), (0, 0, 255), 2)
        for name, marker in self.markers.items():
            if marker.box is not None:
                x, y, w, h = marker.box
                cv2.rectangle(frame, (x - 4, y - 4), (x + w + 4, y + h + 4), config.MARKER_COLORS[name], 2)
                draw_text(frame, config.MARKER_NAMES[name], (x + w + 8, y + h), config.MARKER_COLORS[name], 0.5, 1)
        return frame

    def get_swing(self) -> dict:
        swing = {key: np.array(self.data[key], dtype=float) for key in self.KEYS if key != "jpg"}
        swing["jpg"] = list(self.data["jpg"])
        swing["background"] = self.background
        swing["mm_per_px"] = self.mm_per_px
        # Length of the club in the image: from the glove to the club head at address
        swing["club_length"] = get_distance(self.address["glove"]["centre"], self.address["club"]["centre"]) if self.address else np.nan
        t = swing["t"]
        swing["fps"] = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 else self.fps   # real frames per second
        return swing


def analyse_video(videopath: str, calib: dict, window: tuple = None, markers: dict = config.MARKERS, show: bool = False,
                  save_path: str = None):
    """window - (start, end) of the swing inside the video [s]. save_path - saves the tracking as a video"""
    cap = cv2.VideoCapture(videopath)
    if not cap.isOpened():
        print('Error: Could not open the video file')
        return None
    # A video saved with the slow-motion effect has its time stretched: the real time is recovered
    stretch = config.TIME_STRETCH.get(os.path.basename(videopath), 1)
    fps = cap.get(cv2.CAP_PROP_FPS) * stretch

    if config.EMPTY_VIDEO is not None:
        background = get_background(videopath, calib)
    else:
        # The video begins with the empty scene
        frames = []
        for _ in range(int(config.BACKGROUND_SECONDS * fps)):
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(prepare_frame(frame, calib))
        background = build_background(frames)
    tracker = SwingTracker(background, get_scale(calib, background.shape[1]), fps, markers)

    out = None
    if save_path is not None:
        out = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'XVID'), 30, background.shape[1::-1])
    previous = time.time()
    while cap.grab():
        # Time of the frame written in the file: it cannot be counted, because the iPhone drops frames in slow motion
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if window is not None and t < window[0]:
            continue
        if window is not None and t > window[1]:
            break
        frame = prepare_frame(cap.retrieve()[1], calib)
        tracker.update(frame, t / stretch)
        if show or out is not None:
            now = time.time()
            tracker.draw(frame)
            draw_text(frame, f"FPS: {1 / max(now - previous, 1e-6):.0f}", (10, 30), (0, 255, 0), 0.8)
            previous = now
            if out is not None:
                out.write(frame)
            if show:
                cv2.imshow("SwingVision", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    cap.release()
    if out is not None:
        out.release()
    if show:
        cv2.destroyAllWindows()
    return tracker.get_swing()


def fill_gaps(values: np.array, t: np.array, max_gap: float) -> np.array:
    """Interpolates in time the samples that are missing (nan), but only in gaps of up to max_gap seconds"""
    values = np.array(values, dtype=float)
    columns = values.reshape(len(values), -1)
    index = np.arange(len(values))
    for column in columns.T:
        valid = ~np.isnan(column)
        if valid.sum() < 2:
            continue
        # Valid sample before and after every sample: the time between them is the length of the gap
        before = np.maximum.accumulate(np.where(valid, index, -1))
        after = np.minimum.accumulate(np.where(valid, index, len(index))[::-1])[::-1]
        inside = ~valid & (before >= 0) & (after < len(index))
        short = inside.copy()
        short[inside] = t[after[inside]] - t[before[inside]] <= max_gap
        # The frames are not equally spaced in time (dropped frames), so the interpolation is done with their real time
        column[short] = np.interp(t[short], t[valid], column[valid])
    return columns.reshape(values.shape)


def smooth(values: np.array, window: int) -> np.array:
    # Moving average: the derivative amplifies the noise, so the trajectories are smoothed before deriving
    if window < 3:
        return values
    kernel = np.ones(window) / window
    columns = values.reshape(len(values), -1)
    padded = np.pad(columns, ((window // 2, window // 2), (0, 0)), mode="edge")
    smoothed = np.column_stack([np.convolve(column, kernel, mode="valid") for column in padded.T])
    return smoothed.reshape(values.shape)


def prepare_trajectories(swing: dict):
    window = int(round(config.SMOOTH_SECONDS * swing["fps"]))
    window += 1 - window % 2   # odd, so the average is centred
    # With few frames per second (live mode) a gap of two frames is already longer than MAX_GAP_SECONDS
    gap = max(config.MAX_GAP_SECONDS, 3 / swing["fps"])
    t = swing["t"]
    # Where a marker is not seen for long (the club head out of the image) the trajectory stays empty (nan)
    hands = fill_gaps(swing["glove"], t, gap)
    swing["hands"] = smooth(hands, window)
    swing["head"] = smooth(fill_gaps(swing["nose"], t, gap), window)
    swing["club_head"] = smooth(fill_gaps(swing["club"], t, gap), window)
    swing["body"] = smooth(fill_gaps(swing["centre"], t, gap), window)
    swing["body_tilt"] = smooth(fill_gaps(swing["tilt"], t, gap), window)
    # The frames are not equally spaced in time (dropped frames), so the velocity is computed with the real time of
    # every frame and it is smoothed afterwards
    swing["hands_speed"] = np.linalg.norm(smooth(np.gradient(hands, t, axis=0), window), axis=1)
    # Continuous angle of the club: unwrap removes the jumps between -180 and 180 degrees
    rotation = np.full(len(t), np.nan)
    valid = ~np.isnan(swing["angle"])
    rotation[valid] = np.unwrap(np.radians(swing["angle"][valid]))
    rotation = fill_gaps(rotation, t, gap)
    swing["rotation"] = smooth(rotation, window)
    # The sticker of the club head is often not seen (out of the image, or blurred when it goes fast), so the position
    # of the club head is rebuilt: from the hands, a club length in the direction of the club
    club_end = hands + swing["club_length"] * np.column_stack([np.cos(rotation), -np.sin(rotation)])
    swing["club_end"] = smooth(club_end, window)
    swing["club_speed"] = np.linalg.norm(smooth(np.gradient(club_end, t, axis=0), window), axis=1)


def find_impact(swing: dict, p1: int, start: int, end: int):
    """Frame between start and end where the club head is back where it was at address (None if it is not seen there)"""
    height = swing["club_head"][p1][1] - swing["head"][p1][1]
    distance = np.linalg.norm(swing["club_end"][start:end + 1] - swing["club_head"][p1], axis=1)
    if len(distance) == 0 or np.isnan(distance).all() or np.nanmin(distance) > config.MAX_IMPACT_DISTANCE * height:
        return None
    return start + int(np.nanargmin(distance))


def detect_positions(swing: dict):
    """Returns {"P1": index, ...} with the index in the arrays of the swing. P2 and P6 are None if the club is not
    seen when it is horizontal. Returns None if there is no swing"""
    if len(swing["t"]) < 10 or np.isnan(swing["glove"]).all() or np.isnan(swing["club"]).all() or np.isnan(swing["nose"]).all():
        return None
    prepare_trajectories(swing)
    t, hands, club = swing["t"], swing["hands"], swing["club_head"]
    speed = np.nan_to_num(swing["hands_speed"])

    # The downswing is the fastest movement of the hands
    fastest = int(np.argmax(speed))
    still = speed < config.STILL_SPEED_RATIO * speed[fastest]

    # P4 (top): highest point of the hands before the fastest moment (y grows downwards)
    start = int(np.searchsorted(t, t[fastest] - config.MAX_BACKSWING_SECONDS))
    heights = hands[start:fastest + 1, 1]
    if np.isnan(heights).all():
        return None
    # The hands hardly move at the top: the middle of the frames within 1 px of the highest point is taken
    p4 = start + int(np.median(np.where(heights <= np.nanmin(heights) + 1)[0]))

    # P1 (address): walking back from the top through the backswing, until the hands are still
    i = p4
    while i > 0 and still[i]:
        i -= 1
    while i > 0 and not still[i]:
        i -= 1
    p1 = i
    if p1 == 0 or p4 - p1 < 3 or np.isnan(club[p1]).any() or np.isnan(swing["head"][p1]).any():
        return None

    # P7 (impact): the club head comes back to where it was at address. If the club is not seen then, the hands
    # are used: they come back to their place at address a little earlier
    end = int(np.searchsorted(t, t[p4] + config.MAX_DOWNSWING_SECONDS))
    p7 = find_impact(swing, p1, p4 + 1, end)
    if p7 is None:
        distance = np.linalg.norm(hands[p4 + 1:end + 1] - hands[p1], axis=1)
        if len(distance) == 0 or np.isnan(distance).all():
            return None
        p7 = p4 + 1 + int(np.nanargmin(distance))

    # P2 and P6 (club horizontal): the sine of the angle changes sign when the club head passes the height of the hands
    sine = np.sin(swing["rotation"])
    up = [i for i in range(p1 + 1, p4 + 1) if sine[i - 1] < 0 <= sine[i]]
    down = [i for i in range(p4 + 1, p7 + 1) if sine[i - 1] >= 0 > sine[i]]
    closest = lambda i: i if abs(sine[i]) < abs(sine[i - 1]) else i - 1
    p2 = closest(up[0]) if up else None       # first time it goes above the hands in the backswing
    p6 = closest(down[-1]) if down else None  # last time it goes below the hands in the downswing
    return {"P1": p1, "P2": p2, "P4": p4, "P6": p6, "P7": p7}


def get_position_measures(swing: dict, positions: dict) -> dict:
    """Measures of the positions that are known (P1 is always needed: the other ones are measured from it)"""
    # Positions are relative to the club head at address and divided by the height of the player (club head -
    # nose at address), so that players of different size or at a different distance can be compared
    p1 = positions["P1"]
    origin = swing["club_head"][p1]
    height = origin[1] - swing["head"][p1][1]
    swing["origin"], swing["height"] = origin, height

    # The club turns one way in the backswing: clockwise if the hands go to the left of the image (right-handed player)
    later = [i for name, i in positions.items() if name != "P1" and i is not None]
    direction = -1 if later and swing["hands"][later[0]][0] > swing["hands"][p1][0] else 1

    measures = {}
    for name, i in positions.items():
        if i is None:
            continue
        measures[f"{name}.hands_x"] = (swing["hands"][i][0] - origin[0]) / height
        measures[f"{name}.hands_y"] = (origin[1] - swing["hands"][i][1]) / height
        measures[f"{name}.head_x"] = (swing["head"][i][0] - swing["head"][p1][0]) / height
        measures[f"{name}.head_y"] = (swing["head"][p1][1] - swing["head"][i][1]) / height
        # Turn of the club since the address, between -90 and 270 degrees (about 0 at impact, not 360)
        turn = direction * np.degrees(swing["rotation"][p1] - swing["rotation"][i])
        measures[f"{name}.club"] = (turn + 90) % 360 - 90
        measures[f"{name}.sway"] = (swing["body"][i][0] - swing["body"][p1][0]) / height
        measures[f"{name}.tilt"] = swing["body_tilt"][i]
    # What has not been seen (nan) is not a measure
    return {key: float(value) for key, value in measures.items() if not np.isnan(value)}


def compute_measures(swing: dict, positions: dict) -> dict:
    t = swing["t"]
    p1, p4, p7 = positions["P1"], positions["P4"], positions["P7"]
    measures = get_position_measures(swing, positions)

    measures["tempo"] = (t[p4] - t[p1]) / (t[p7] - t[p4])
    # Maximum speed in the downswing, until the impact
    if not np.isnan(swing["club_speed"][p4:p7 + 1]).all():
        peak = p4 + int(np.nanargmax(swing["club_speed"][p4:p7 + 1]))
        measures["club_peak"] = (t[peak] - t[p7]) * 1000   # ms, negative = before the impact
        if swing["mm_per_px"] is not None:
            measures["club_speed"] = swing["club_speed"][peak] * swing["mm_per_px"] / 1000
    if swing["mm_per_px"] is not None:
        measures["hands_speed"] = np.nanmax(swing["hands_speed"][p4:p7 + 1]) * swing["mm_per_px"] / 1000
    return {key: float(value) for key, value in measures.items() if not np.isnan(value)}


class LivePositions:
    """Finds the P positions while the swing is happening, with the last frame of the tracker every time.
    It does not know what comes next, so every position is decided with what has been seen until then"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.positions = {}      # {"P1": index in the data of the tracker, ...}, in the order they are found
        self.recent = []         # (t, hands, club head) of the last moments, to know if the player is still
        self.sine = None         # (index, sine) of the last angle of the club that was seen
        self.top = None          # (index, y) of the highest point of the hands in the backswing
        self.closest = None      # closest distance of the hands to their place at address in the downswing
        self.lost = 0            # frames in a row without seeing the hands or the club
        self.seen = None         # time of the last frame where the hands or the club head were seen
        self.too_fast = False    # the swing was too fast for the camera: it cannot be followed

    def is_still(self, t: float, hands: tuple, club: tuple, height: float) -> bool:
        # The club head is watched too: the backswing begins with it, when the hands have hardly moved
        self.recent = [old for old in self.recent if t - old[0] <= config.LIVE_STILL_SECONDS] + [(t, hands, club)]
        watched = t - self.recent[0][0]
        moved = np.nanmax([get_distance(point, old[k]) for old in self.recent for k, point in [(1, hands), (2, club)]])
        return watched > 0.8 * config.LIVE_STILL_SECONDS and moved < config.LIVE_STILL * height

    def update(self, tracker: SwingTracker):
        """Returns the name of the position found in this frame (None in most of them)"""
        data = tracker.data
        i = len(data["t"]) - 1
        hands, angle = data["glove"][i], data["angle"][i]
        seen = tracker.address is not None and not np.isnan(hands[0])
        self.lost = 0 if seen and not np.isnan(angle) else self.lost + 1
        # The swing is being followed while the hands or the club head are seen (at the top of the backswing the hands
        # can be hidden behind the head for a while)
        if seen or (tracker.address is not None and not np.isnan(data["club"][i][0])):
            self.seen = data["t"][i]
        if "P1" in self.positions and "P7" not in self.positions and data["t"][i] - self.seen > config.LIVE_MAX_BLIND:
            if "P2" not in self.positions:
                # The club has not gone up yet: the player has left the address without making a swing
                tracker.clear()
                self.reset()
                return None
            # With few frames per second, in a fast swing the markers are a blur and they are lost. What comes after
            # cannot be trusted (the player coming back to the address looks like an impact): the swing ends here
            self.positions["P7"], self.too_fast = None, True
            return "P7"
        if not seen:
            return None
        # The same happens if the club turns too much from one frame to the next (both markers seen in the two frames):
        # the camera sees too little of the swing to follow two markers of the same colour without exchanging them
        if tracker.careful and "P2" in self.positions and "P7" not in self.positions and \
                all(data["detected"][i][1:]) and all(data["detected"][i - 1][1:]):
            if abs((angle - data["angle"][i - 1] + 180) % 360 - 180) > config.LIVE_MAX_TURN:
                self.positions["P7"], self.too_fast = None, True
                return "P7"
        nose, glove, club = [tracker.address[key]["centre"] for key in ["nose", "glove", "club"]]
        height = club[1] - nose[1]
        near, drop = config.MAX_IMPACT_DISTANCE * height, config.LIVE_DROP * height
        still = self.is_still(data["t"][i], hands, data["club"][i], height)
        sine = np.sin(np.radians(angle)) if not np.isnan(angle) else None
        # The club hangs from the hands to the ground, as at address and at impact
        vertical = sine is not None and sine < -np.cos(np.radians(config.LIVE_ADDRESS_ANGLE))
        # The club head passes the height of the hands when the sine of the angle of the club changes sign: of the
        # two frames (the last one where the angle was seen and this one), the one where the club is closer to
        # horizontal is taken
        up = down = False
        if sine is not None and self.sine is not None:
            up, down = self.sine[1] < 0 <= sine, self.sine[1] >= 0 > sine
            crossing = self.sine[0] if abs(self.sine[1]) < abs(sine) else i

        found = None
        p1 = self.positions.get("P1")
        if "P4" not in self.positions:
            if still and vertical and i > 0 and not np.isnan(data["club"][i][0]) and not np.isnan(data["nose"][i][0]):
                # P1 (address): the last frame with the player still and the three stickers seen. What happened
                # before is not part of the swing, so the tracker forgets it (but one frame: a velocity needs two)
                found = "P1" if p1 is None else None
                tracker.set_address()
                tracker.forget(i - 1)
                i = 1
                self.positions, self.top = {"P1": 1}, (1, hands[1])
            elif p1 is not None:
                # P2: the club head goes above the hands for the first time
                if "P2" not in self.positions and up:
                    self.positions["P2"], found = crossing, "P2"
                # P4 (top): the highest point of the hands (y grows downwards), known when they start to come down
                if hands[1] < self.top[1]:
                    self.top = (i, hands[1])
                elif hands[1] > self.top[1] + drop and self.top[1] < data["glove"][p1][1] - near:
                    self.positions["P4"], found = self.top[0], "P4"
        elif "P7" not in self.positions:
            # P6: the club head goes below the hands again
            if "P6" not in self.positions and down:
                self.positions["P6"], found = crossing, "P6"
            # P7 (impact): it has happened when the hands have gone past their place at address, or when the player
            # stops there. The frame is the one where the club head is back where it was at address, as in a recorded
            # swing. If the club has not been seen there, the impact is not compared (None)
            distance = get_distance(hands, data["glove"][p1])
            self.closest = distance if self.closest is None else min(self.closest, distance)
            if self.closest < near and (distance > near or (still and vertical)):
                swing = tracker.get_swing()
                prepare_trajectories(swing)
                self.positions["P7"], found = find_impact(swing, p1, self.positions["P4"] + 1, i), "P7"
        if sine is not None:
            self.sine = (i, sine)
        return found

    def get_measures(self, tracker: SwingTracker) -> dict:
        """Measures of the positions found until now, the same ones as in a recorded swing"""
        swing = tracker.get_swing()
        prepare_trajectories(swing)
        return get_position_measures(swing, self.positions)


def get_position_images(swing: dict, positions: dict) -> dict:
    images = {}
    for name, i in positions.items():
        if i is None:
            continue
        frame = cv2.imdecode(swing["jpg"][i], cv2.IMREAD_COLOR)
        foreground, silhouette = segment_player(frame, swing["background"])
        images[name] = (frame, foreground, silhouette)
    return images


def get_live_scale(tracker: SwingTracker) -> float:
    """Metres of a pixel in live mode, from the two markers of the club at address: the real distance between them is known"""
    hands, club = tracker.address["glove"]["centre"], tracker.address["club"]["centre"]
    return config.LIVE_MARKER_DISTANCE / get_distance(hands, club)


def get_club_speeds(tracker: SwingTracker, stretch: float = 1) -> tuple:
    """Speed of the club head in every frame of the tracker [m/s], nan where its marker was not seen. Each one is
    measured in a straight line from the last frame, at least LIVE_SPEED_FRAMES before, where the marker was seen. When
    the marker is lost for some frames (blurred near the impact), the first speed after them is the mean of that stretch.
    stretch - in a video saved in slow motion, time goes this many times slower than reality
    Returns the speeds and how many frames each one covers"""
    t = np.array(tracker.data["t"]) / stretch
    club = np.array(tracker.data["club"], dtype=float).reshape(-1, 2)
    scale = get_live_scale(tracker)
    seen = np.flatnonzero(~np.isnan(club[:, 0]))
    speeds, frames = np.full(len(t), np.nan), np.zeros(len(t), dtype=int)
    for i in seen:
        before = seen[seen <= i - config.LIVE_SPEED_FRAMES]
        if len(before) > 0:
            speeds[i] = get_distance(club[i], club[before[-1]]) * scale / (t[i] - t[before[-1]])
            frames[i] = i - before[-1]
    return speeds, frames


def get_tracking_quality(swing: dict, positions: dict) -> dict:
    detected = swing["detected"][positions["P1"]:positions["P7"] + 1]
    return {config.MARKER_NAMES[name]: 100 * detected[:, k].mean() for k, name in enumerate(config.MARKERS)}
