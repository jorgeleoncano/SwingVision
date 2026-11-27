import cv2
import numpy as np
from typing import List

import config
from utils import draw_text


def get_color_masks(hsv: np.array) -> dict:
    masks = {}
    for color, ranges in config.SHAPE_HUES.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for low, high in ranges:
            in_range = cv2.inRange(hsv, (low, config.COLOR_MIN_SATURATION, config.COLOR_MIN_VALUE), (high, 255, 255))
            mask = cv2.bitwise_or(mask, in_range)
        masks[color] = mask
    # Black is dark and has no colour. The saturation cannot be used: in a very dark pixel it is only noise, so the
    # difference between its largest and its smallest channel (saturation * value) is used instead
    chroma = hsv[:, :, 1].astype(np.uint16) * hsv[:, :, 2] // 255
    black = (hsv[:, :, 2] <= config.BLACK_MAX_VALUE) & (chroma <= config.BLACK_MAX_CHROMA)
    masks["black"] = black.astype(np.uint8) * 255
    return masks


def get_paper_mask(hsv: np.array) -> np.array:
    # White paper is bright and has no colour (skin, hair and clothes are darker or more saturated)
    return (hsv[:, :, 1] < config.PAPER_MAX_SATURATION) & (hsv[:, :, 2] > config.PAPER_MIN_VALUE)


def get_paper_around(paper: np.array, contour: np.array) -> float:
    # The shape is printed on paper: fraction of the pixels around it that are paper
    blob = np.zeros(paper.shape, np.uint8)
    cv2.drawContours(blob, [contour], -1, 255, -1)
    width = int(max(3, 0.25 * np.sqrt(cv2.contourArea(contour))))
    outer = cv2.dilate(blob, np.ones((2 * width + 1, 2 * width + 1), np.uint8))
    inner = cv2.dilate(blob, np.ones((5, 5), np.uint8))   # the edge of the shape is mixed with the paper
    return float(paper[(outer > 0) & (inner == 0)].mean())


def get_polygon(contour: np.array) -> np.array:
    """Polygon that approximates the contour. It is computed on the convex hull, so that a dent of noise in a
    side does not become a vertex"""
    hull = cv2.convexHull(contour)
    return cv2.approxPolyDP(hull, config.POLYGON_EPSILON * cv2.arcLength(hull, True), True)


def get_side_ratio(polygon: np.array) -> float:
    # Shortest side / longest side: 1 in a regular polygon, less if it is seen from one side
    points = polygon.reshape(-1, 2).astype(float)
    sides = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)
    return float(sides.min() / sides.max())


def find_candidates(frame: np.array) -> List[dict]:
    """Every blob with the colour and the size of a shape, with the values of the checks of a card"""
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (3, 3), 0), cv2.COLOR_BGR2HSV)
    paper = get_paper_mask(hsv)
    min_area, max_area = config.SHAPE_AREA[0] * paper.size, config.SHAPE_AREA[1] * paper.size

    candidates = []
    for color, mask in get_color_masks(hsv).items():
        # The opening removes thin lines and isolated pixels, only the filled shapes are left
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if not min_area < area < max_area:
                continue
            polygon = get_polygon(contour)
            candidates.append({"color": color, "contour": contour, "polygon": polygon, "sides": len(polygon),
                               "solidity": area / cv2.contourArea(cv2.convexHull(contour)),
                               "fill": area / max(cv2.contourArea(polygon), 1),
                               "side_ratio": get_side_ratio(polygon), "paper": get_paper_around(paper, contour)})
    return candidates


def is_card(candidate: dict) -> bool:
    """A card is a filled regular polygon on white paper, with the number of sides of its colour"""
    return (candidate["sides"] == config.SHAPE_SIDES[candidate["color"]]
            and candidate["solidity"] > config.MIN_SOLIDITY and candidate["fill"] > config.MIN_POLYGON_FILL
            and candidate["side_ratio"] > config.MIN_SIDE_RATIO and candidate["paper"] > config.MIN_PAPER_AROUND)


def detect_card(frame: np.array):
    """Detects the card shown to the camera: a polygon of a colour on white paper, with the sides of that colour

    Returns:
        tuple: color (str or None), polygon (vertices or None)
    """
    cards = [candidate for candidate in find_candidates(frame) if is_card(candidate)]
    if len(cards) == 0:
        return None, None
    card = max(cards, key=lambda candidate: cv2.contourArea(candidate["contour"]))
    return card["color"], card["polygon"]


def get_card_name(color: str) -> str:
    return f"{config.SHAPE_NAMES[config.SHAPE_SIDES[color]]} {config.COLOR_NAMES[color]}"


def draw_detection(frame: np.array, color, polygon) -> np.array:
    if polygon is None:
        return frame
    cv2.polylines(frame, [polygon], True, (0, 255, 255), 2)
    for x, y in polygon.reshape(-1, 2):
        cv2.circle(frame, (int(x), int(y)), 4, (255, 0, 255), -1)
    x, y, w, h = cv2.boundingRect(polygon)
    draw_text(frame, get_card_name(color), (x, max(y - 10, 20)), (0, 255, 0))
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

    def update(self, color, now: float) -> str:
        if self.state == "granted":
            return self.state

        # The sequence is forgotten if too much time passes without showing a card
        if self.sequence and now - self.last_time > self.timeout:
            self.reset()

        if color is None:
            # One frame without card can be a detection failure: the card has been taken away after several
            self.empty_count += 1
            if self.empty_count >= self.release_frames:
                self.released = True
                self.candidate = None
                self.count = 0
            return self.state

        self.empty_count = 0
        if color == self.candidate:
            self.count += 1
        else:
            self.candidate = color
            self.count = 1

        # A card is accepted only once: it must be stable and the previous card must have been taken away
        if self.released and self.count >= self.accept_frames:
            self.state = "waiting"
            self.sequence.append(color)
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
            names = " ".join(config.COLOR_NAMES[color] for color in self.sequence)
            draw_text(frame, f"Secuencia {len(self.sequence)}/{self.length}: {names}", (10, 60), (255, 255, 255), 0.8)
        return frame
