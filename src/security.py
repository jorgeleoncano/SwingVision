import cv2
import numpy as np
from typing import List

import config
from utils import draw_text


def get_ink_mask(hsv: np.array) -> np.array:
    # Printed ink is dark and has no colour. The saturation cannot be used: in a very dark pixel it is only noise, so
    # the difference between its largest and its smallest channel (saturation * value) is used instead
    chroma = hsv[:, :, 1].astype(np.uint16) * hsv[:, :, 2] // 255
    ink = (hsv[:, :, 2] <= config.INK_MAX_VALUE) & (chroma <= config.INK_MAX_CHROMA)
    return ink.astype(np.uint8) * 255


def get_paper_mask(hsv: np.array) -> np.array:
    # White paper is bright and has no colour (skin, hair and clothes are darker or more saturated)
    return (hsv[:, :, 1] < config.PAPER_MAX_SATURATION) & (hsv[:, :, 2] > config.PAPER_MIN_VALUE)


def get_ring(shape: tuple, contour: np.array) -> np.array:
    # Pixels around the shape, without its edge (which is mixed with the paper)
    blob = np.zeros(shape, np.uint8)
    cv2.drawContours(blob, [contour], -1, 255, -1)
    width = int(max(3, 0.25 * np.sqrt(cv2.contourArea(contour))))
    outer = cv2.dilate(blob, np.ones((2 * width + 1, 2 * width + 1), np.uint8))
    inner = cv2.dilate(blob, np.ones((5, 5), np.uint8))
    return (outer > 0) & (inner == 0)


def refine_contour(value: np.array, paper: np.array, contour: np.array):
    """The fixed threshold of the ink is close to the brightness of the ink, so in the image (never perfectly sharp)
    it makes the shape smaller and cuts its corners, and it depends on how dark the ink is printed and on the light.
    The real edge is where the brightness is halfway between the ink and the paper around it

    Returns:
        tuple: contour with that threshold, brightness of the ink / brightness of the paper
    """
    ring = get_ring(value.shape, contour) & paper
    if not ring.any():
        return contour, 1.0
    blob = np.zeros(value.shape, np.uint8)
    cv2.drawContours(blob, [contour], -1, 255, -1)
    ink_level, paper_level = np.median(value[blob > 0]), np.median(value[ring])
    # Only the neighbourhood of the shape is thresholded again
    x, y, w, h = cv2.boundingRect(contour)
    margin = max(w, h) // 4
    x0, y0 = max(x - margin, 0), max(y - margin, 0)
    dark = (value[y0:y + h + margin, x0:x + w + margin] < (ink_level + paper_level) / 2).astype(np.uint8)
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Of the dark regions of the neighbourhood, the shape is the one that contains the centre of the blob
    m = cv2.moments(contour)
    centre = (m["m10"] / m["m00"] - x0, m["m01"] / m["m00"] - y0)
    inside = [found for found in contours if cv2.pointPolygonTest(found, centre, False) >= 0]
    if inside:
        contour = inside[0] + np.array([x0, y0])
    return contour, ink_level / max(paper_level, 1)


def get_paper_around(paper: np.array, contour: np.array) -> float:
    # The shape is printed on paper: fraction of the pixels around it that are paper
    return float(paper[get_ring(paper.shape, contour)].mean())


def get_polygon(contour: np.array) -> np.array:
    """Polygon that approximates the contour. It is computed on the convex hull, so that a dent of noise in a
    side does not become a vertex"""
    hull = cv2.convexHull(contour)
    return cv2.approxPolyDP(hull, config.POLYGON_EPSILON * cv2.arcLength(hull, True), True)


def get_sides(polygon: np.array) -> np.array:
    """Lengths of the sides of the polygon. In the image a sharp corner looks cut (the tip of a triangle is too
    thin to be seen), which adds a very short edge to the polygon: those edges are corners, not sides"""
    points = polygon.reshape(-1, 2).astype(float)
    lengths = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)
    return lengths[lengths > config.MIN_SIDE_LENGTH * lengths.max()]


def find_candidates(frame: np.array) -> List[dict]:
    """Every dark blob with the size of a shape, with the values of the checks of a card"""
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (3, 3), 0), cv2.COLOR_BGR2HSV)
    paper = get_paper_mask(hsv)
    min_area, max_area = config.SHAPE_AREA[0] * paper.size, config.SHAPE_AREA[1] * paper.size
    # The opening removes thin lines and isolated pixels, only the filled shapes are left
    mask = cv2.morphologyEx(get_ink_mask(hsv), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for contour in contours:
        if not min_area < cv2.contourArea(contour) < max_area:
            continue
        contour, ink_ratio = refine_contour(hsv[:, :, 2], paper, contour)
        area = cv2.contourArea(contour)
        if not min_area < area < max_area:
            continue
        polygon = get_polygon(contour)
        sides = get_sides(polygon)
        candidates.append({"contour": contour, "polygon": polygon, "sides": len(sides), "ink_ratio": ink_ratio,
                           "solidity": area / cv2.contourArea(cv2.convexHull(contour)),
                           "fill": area / max(cv2.contourArea(polygon), 1),
                           "side_ratio": float(sides.min() / sides.max()), "paper": get_paper_around(paper, contour)})
    return candidates


def is_card(candidate: dict) -> bool:
    """A card is a filled regular polygon of 3 to 6 sides on white paper"""
    return (candidate["sides"] in config.SHAPE_NAMES and candidate["ink_ratio"] < config.MAX_INK_RATIO
            and candidate["solidity"] > config.MIN_SOLIDITY and candidate["fill"] > config.MIN_POLYGON_FILL
            and candidate["side_ratio"] > config.MIN_SIDE_RATIO and candidate["paper"] > config.MIN_PAPER_AROUND)


def detect_card(frame: np.array):
    """Detects the card shown to the camera: a black regular polygon on white paper

    Returns:
        tuple: shape (str or None, the name of the polygon), polygon (vertices or None)
    """
    cards = [candidate for candidate in find_candidates(frame) if is_card(candidate)]
    if len(cards) == 0:
        return None, None
    # If there are several, the one with more paper around it (a card is all paper; a dark piece of furniture is not)
    card = max(cards, key=lambda candidate: (round(candidate["paper"], 1), cv2.contourArea(candidate["contour"])))
    return config.SHAPE_NAMES[card["sides"]], card["polygon"]


def draw_detection(frame: np.array, shape, polygon) -> np.array:
    if polygon is None:
        return frame
    cv2.polylines(frame, [polygon], True, (0, 255, 255), 2)
    for x, y in polygon.reshape(-1, 2):
        cv2.circle(frame, (int(x), int(y)), 4, (255, 0, 255), -1)
    x, y, w, h = cv2.boundingRect(polygon)
    draw_text(frame, shape, (x, max(y - 10, 20)), (0, 255, 0))
    return frame


class SequenceDecoder:
    """state - "waiting" (sequence not complete), "granted" (access for self.user) or "denied" (wrong sequence)"""

    def __init__(self, users: dict = config.USERS, accept_frames: int = config.ACCEPT_FRAMES,
                 release_frames: int = config.RELEASE_FRAMES, timeout: float = config.SEQUENCE_TIMEOUT):
        self.users = users
        self.accept_frames = accept_frames
        self.release_frames = release_frames
        self.timeout = timeout
        self.length = len(next(iter(users.values())))
        self.reset()

    def reset(self):
        self.sequence = []
        self.state = "waiting"
        self.user = None
        self.candidate = None    # card seen in the last frames
        self.count = 0           # consecutive frames with the candidate
        self.empty_count = 0     # consecutive frames without any card
        self.released = True     # True when the previous card has already been taken away
        self.last_time = None    # time of the last accepted card

    def update(self, shape, now: float) -> str:
        if self.state == "granted":
            return self.state

        # The sequence is forgotten if too much time passes without showing a card
        if self.sequence and now - self.last_time > self.timeout:
            self.reset()

        if shape is None:
            # One frame without card can be a detection failure: the card has been taken away after several
            self.empty_count += 1
            if self.empty_count >= self.release_frames:
                self.released = True
                self.candidate = None
                self.count = 0
            return self.state

        self.empty_count = 0
        if shape == self.candidate:
            self.count += 1
        else:
            self.candidate = shape
            self.count = 1

        # A card is accepted only once: it must be stable and the previous card must have been taken away
        if self.released and self.count >= self.accept_frames:
            self.state = "waiting"
            self.sequence.append(shape)
            self.released = False
            self.last_time = now
            if len(self.sequence) == self.length:
                self.check_sequence()
        return self.state

    def check_sequence(self):
        for user, code in self.users.items():
            if self.sequence == code:
                self.state = "granted"
                self.user = user
                return
        self.sequence = []
        self.state = "denied"

    def draw(self, frame: np.array) -> np.array:
        if self.state == "granted":
            draw_text(frame, f"Acceso concedido: {self.user}", (10, 60), (0, 255, 0), 0.8)
        elif self.state == "denied":
            draw_text(frame, "Acceso denegado: secuencia incorrecta", (10, 60), (0, 0, 255), 0.8)
        else:
            draw_text(frame, f"Secuencia {len(self.sequence)}/{self.length}: {' '.join(self.sequence)}", (10, 60), (255, 255, 255), 0.8)
        return frame
