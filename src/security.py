import cv2
import numpy as np
from typing import List

import config
from utils import draw_text


def get_regions(value: np.array) -> List:
    """Regions of the image closed by edges. An edge does not depend on how dark the ink is printed or on the light of
    the room: only on the step of brightness between the shape and the paper"""
    edges = cv2.Canny(value, *config.SHAPE_CANNY)
    # The edges are made thicker so that the outline of a shape has no gaps
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    contours, hierarchy = cv2.findContours(cv2.bitwise_not(edges), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    # Only the outer contour of every region (the inner ones are the outlines of what is inside it)
    return [contour for contour, links in zip(contours, hierarchy[0]) if links[3] == -1]


def get_ring(shape: tuple, contour: np.array) -> np.array:
    # Pixels around the shape, without its edge (which is mixed with the paper)
    blob = np.zeros(shape, np.uint8)
    cv2.drawContours(blob, [contour], -1, 255, -1)
    width = int(max(3, 0.25 * np.sqrt(cv2.contourArea(contour))))
    outer = cv2.dilate(blob, np.ones((2 * width + 1, 2 * width + 1), np.uint8))
    inner = cv2.dilate(blob, np.ones((5, 5), np.uint8))
    return (outer > 0) & (inner == 0)


def refine_contour(value: np.array, contour: np.array):
    """The region between the edges is a little smaller than the shape and its corners are rounded. The real edge
    is where the brightness is halfway between the ink and the paper around it

    Returns:
        tuple: contour with that threshold (None if the region is not darker than what is around it),
               brightness of the ink, brightness of the paper
    """
    blob = np.zeros(value.shape, np.uint8)
    cv2.drawContours(blob, [contour], -1, 255, -1)
    ring = get_ring(value.shape, contour)
    if not ring.any():
        return None, 0, 0
    ink_level, paper_level = float(np.median(value[blob > 0])), float(np.median(value[ring]))
    if ink_level >= paper_level:
        return None, ink_level, paper_level
    dark = (value < (ink_level + paper_level) / 2).astype(np.uint8)
    # Outer contour of every dark region of the neighbourhood, also of the ones that are inside another one
    contours, hierarchy = cv2.findContours(dark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    contours = [found for found, links in zip(contours, hierarchy[0]) if links[3] == -1]
    # The shape is the dark region that contains the centre. If the card is in front of something dark (a grey
    # wall, dark clothes), that dark region goes all around the card and contains the centre too: the shape is
    # the smallest one
    m = cv2.moments(contour)
    centre = (m["m10"] / m["m00"], m["m01"] / m["m00"])
    inside = [found for found in contours if cv2.pointPolygonTest(found, centre, False) >= 0]
    return (min(inside, key=cv2.contourArea) if inside else None), ink_level, paper_level


def get_paper_around(hsv: np.array, contour: np.array, ink_level: float, paper_level: float) -> float:
    # The shape is printed on white paper: fraction of the pixels around it that are brighter than the edge of the
    # shape and have no colour (skin and clothes are more saturated)
    paper = (hsv[:, :, 2] > (ink_level + paper_level) / 2) & (hsv[:, :, 1] < config.PAPER_MAX_SATURATION)
    ring = get_ring(paper.shape, contour)
    return float(paper[ring].mean()) if ring.any() else 0.0


def get_chroma(hsv: np.array, contour: np.array) -> float:
    # Printed ink has no colour. The saturation cannot be used: in a very dark pixel it is only noise, so the
    # difference between its largest and its smallest channel (saturation * value) is used instead
    blob = np.zeros(hsv.shape[:2], np.uint8)
    cv2.drawContours(blob, [contour], -1, 255, -1)
    chroma = hsv[:, :, 1].astype(np.uint16) * hsv[:, :, 2] // 255
    return float(np.median(chroma[blob > 0]))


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


def get_radius_ratio(polygon: np.array) -> float:
    # In a regular polygon all the vertices are at the same distance from the centre (in a shoe or a head they are not)
    m = cv2.moments(polygon)
    centre = (m["m10"] / max(m["m00"], 1), m["m01"] / max(m["m00"], 1))
    radii = np.linalg.norm(polygon.reshape(-1, 2) - centre, axis=1)
    return float(radii.min() / radii.max())


def find_candidates(frame: np.array) -> List[dict]:
    """Every region closed by edges with the size of a shape and darker than what is around it, with the values of
    the checks of a card. The contour and the polygon are in the coordinates of the frame"""
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    min_area, max_area = config.SHAPE_AREA[0] * frame.shape[0] * frame.shape[1], config.SHAPE_AREA[1] * frame.shape[0] * frame.shape[1]

    candidates = []
    for contour in get_regions(hsv[:, :, 2]):
        if not min_area < cv2.contourArea(contour) < max_area:
            continue
        # Only the neighbourhood of the region is used from here on: it is much faster than the whole image
        x, y, w, h = cv2.boundingRect(contour)
        margin = max(w, h) // 3
        corner = np.array([max(x - margin, 0), max(y - margin, 0)])
        window = hsv[corner[1]:y + h + margin, corner[0]:x + w + margin]
        contour, ink_level, paper_level = refine_contour(window[:, :, 2], contour - corner)
        if contour is None or cv2.contourArea(contour) < min_area:
            continue
        area = cv2.contourArea(contour)
        polygon = get_polygon(contour)
        sides = get_sides(polygon)
        candidates.append({"contour": contour + corner, "polygon": polygon + corner, "sides": len(sides),
                           "ink_ratio": ink_level / paper_level, "chroma": get_chroma(window, contour),
                           "radius_ratio": get_radius_ratio(polygon),
                           "solidity": area / cv2.contourArea(cv2.convexHull(contour)),
                           "fill": area / max(cv2.contourArea(polygon), 1),
                           "side_ratio": float(sides.min() / sides.max()),
                           "paper": get_paper_around(window, contour, ink_level, paper_level)})
    return candidates


def is_card(candidate: dict) -> bool:
    """A card is a filled regular polygon of 3 to 6 sides, clearly darker than the white paper around it"""
    return (candidate["sides"] in config.SHAPE_NAMES and candidate["ink_ratio"] < config.MAX_INK_RATIO
            and candidate["chroma"] < config.INK_MAX_CHROMA
            and candidate["solidity"] > config.MIN_SOLIDITY
            and config.POLYGON_FILL[0] < candidate["fill"] < config.POLYGON_FILL[1]
            and candidate["side_ratio"] > config.MIN_SIDE_RATIO and candidate["radius_ratio"] > config.MIN_RADIUS_RATIO
            and candidate["paper"] > config.MIN_PAPER_AROUND)


def detect_card(frame: np.array):
    """Detects the card shown to the camera: a dark regular polygon printed on white paper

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
        self.last = None         # last card accepted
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

        # A card is accepted only once: it must be stable, and either it is a different card from the previous one
        # (the cards can be changed without waiting) or the previous one has been taken away
        if (self.released or shape != self.last) and self.count >= self.accept_frames:
            self.state = "waiting"
            self.sequence.append(shape)
            self.released, self.last = False, shape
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
