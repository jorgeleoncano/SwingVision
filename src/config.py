import os

# All the parameters of the project are here, so nothing has to be changed inside the code

# ---------------------------------------------------------------- Paths (relative to src)
DATA_PATH = os.path.join("..", "data")
RESULTS_PATH = os.path.join("..", "results")
CALIBRATION_FILE = os.path.join(RESULTS_PATH, "calibration", "calibration.npz")                  # camera of the swings (phone)
WEBCAM_CALIBRATION_FILE = os.path.join(RESULTS_PATH, "calibration", "calibration_webcam.npz")    # camera of the laptop
WEBCAM_CALIBRATION_IMAGES = os.path.join(DATA_PATH, "calibration_webcam")
REFERENCE_PATH = os.path.join(RESULTS_PATH, "reference")

# ---------------------------------------------------------------- Camera and video
CAMERA_INDEX = 0             # camera used in live mode (same meaning as in test.py)
CAMERA_SIZE = (1280, 720)    # resolution asked to the camera
LIVE_MODE = False            # True to add the live part (a slow swing in front of the camera) between the cards and the recorded swing
SWING_VIDEO = os.path.join(DATA_PATH, "videos", "player", "con_experiencia", "IMG_2605_4.mov")   # swing recorded in slow motion that is analysed after the cards (None = no recorded swing)
SWING_WINDOW = (0, 5.35)     # (start, end) of the swing inside that video [s] (None = the whole video). It ends just after the impact: all the measures are taken until the impact, and in the finish the markers cross each other and can be confused
EMPTY_VIDEO = os.path.join(DATA_PATH, "videos", "empty.mov")   # the empty scene, recorded from the same place (None = every video begins with it)
TIME_STRETCH = {"IMG_2605_4.mov": 4}   # {file name: N} for videos saved with the slow-motion effect, where time goes N times slower than reality
SECURITY_VIDEO = None        # path of a video of the cards instead of the live camera (only for tests)
RECORD_FILE = None           # path of an .avi file to save the whole session (for the demo)
WORK_SIZE = 960              # the longest side of every frame is resized to this before processing (None = keep the size)
BACKGROUND_SECONDS = 0.5     # seconds of empty scene used to build the background
MAX_FRAMES = 3000            # frames kept in memory by the tracker (the oldest ones are forgotten)

# ---------------------------------------------------------------- Calibration
PATTERN_SIZE = (8, 6)        # inner corners of the chessboard (columns, rows)
SQUARE_SIZE = 25             # side of a square [mm]
WEBCAM_PATTERN_SIZE = (4, 6) # inner corners of the board used for the camera of the laptop (5 x 7 squares)
MM_PER_PX = 3.4              # scale in the plane of the player, at the working size. Here: golf ball of 42.67 mm = 12.5 px (None = chessboard)

# ---------------------------------------------------------------- Security system
# Code of every player: the shapes of the four cards, in order
USERS = {
    "jorge": ["pentagono", "cuadrado", "triangulo", "hexagono"],
    "alex": ["hexagono", "triangulo", "pentagono", "cuadrado"],
}
# Every card has a black regular polygon printed on white paper. It is recognised by its number of sides
SHAPE_NAMES = {3: "triangulo", 4: "cuadrado", 5: "pentagono", 6: "hexagono"}
SHAPE_CANNY = (40, 100)      # thresholds of the edges of the shapes: the detector does not use how dark the ink is, only its edge
MAX_INK_RATIO = 0.7          # brightness of the shape / brightness of the paper around it (measured: 0.58 with a grey print, 0.3 with a black one)
INK_MAX_CHROMA = 18          # the ink has no colour: largest channel - smallest channel (measured: 8 in a printed shape, 25 in a piece of green wall)
SHAPE_AREA = (0.002, 0.18)   # minimum and maximum area of the shape (fraction of the image): the card is shown close to the camera
POLYGON_EPSILON = 0.03       # precision of the polygon that approximates the contour (fraction of its perimeter)
MIN_SOLIDITY = 0.92          # area of the shape / area of its convex hull: a filled convex polygon has no dents
POLYGON_FILL = (0.92, 1.2)   # area of the shape / area of its polygon: the sides are straight (a circle does not fill a hexagon)
MIN_SIDE_LENGTH = 0.35       # an edge shorter than this fraction of the longest one is a cut corner, not a side
MIN_SIDE_RATIO = 0.65        # shortest side / longest side: the polygons are regular (a screen or a door are not)
MIN_RADIUS_RATIO = 0.75      # nearest vertex / furthest vertex from the centre: the polygons are regular (measured: 0.95 in a card, 0.55 in a shoe)
PAPER_MAX_SATURATION = 75    # the paper around the shape has less colour than this
MIN_PAPER_AROUND = 0.65      # fraction of the pixels around the shape that must look like paper
ACCEPT_FRAMES = 4            # frames in a row with the same card needed to accept it
RELEASE_FRAMES = 15          # frames in a row without any card needed before the same card can be accepted again (half a second: a card that is lost for a moment while it is moved is not counted twice)
SEQUENCE_TIMEOUT = 10        # seconds without showing a card before the sequence is forgotten

# ---------------------------------------------------------------- Player segmentation
DIFF_THRESHOLD = 16          # minimum difference with the background to be foreground (0-255)
FLICKER_MARGIN = 0.15        # extra difference asked to bright surfaces: threshold = DIFF_THRESHOLD + FLICKER_MARGIN * brightness
OPEN_SIZE = 9                # kernel of the opening: larger than the shaft, so the club is not part of the silhouette [px]
CLOSE_SIZE = 15              # kernel of the closing that fills holes [px]
SHADOW_MIN_RATIO = 0.4       # a shadow darkens the background down to this fraction of its brightness, not more
SHADOW_TOLERANCE = 0.2       # and by the same factor in the three channels: maximum difference between their factors
MIN_PART_AREA = 0.2          # a second region is also the player if it is at least this fraction of the largest one...
MAX_PART_GAP = 80            # ...and it is above or below it, closer than this [px]
MIN_PLAYER_AREA = 0.01       # minimum area of the silhouette (fraction of the image)
FLICKER_CORRECTION = True    # the lamps flicker in slow motion: the brightness of the background is adapted to every frame
BACKGROUND_FRAMES = 200      # frames spread over a recorded video used to build its background
PLAYER_ZONE = (0.33, 0.34, 0.69, 0.80)   # x0, y0, x1, y1 (fractions of the image): where the player stands most of the time

# ---------------------------------------------------------------- Tracker
# HSV range of every sticker colour: (lower, upper). Use utils.get_hsv_color_ranges() to find them
ORANGE = ((6, 145, 150), (22, 255, 255))
YELLOW = ((24, 130, 110), (38, 255, 255))
PINK = ((150, 80, 120), (176, 255, 255))
# Stickers of the reference videos: nose, glove and club head, each of a different colour
MARKERS = {"nose": ORANGE, "glove": YELLOW, "club": PINK}
# Stickers of the players: the three of the same colour, so they are told apart by where they are
PLAYER_MARKERS = {"nose": ORANGE, "glove": ORANGE, "club": ORANGE}
MARKER_COLORS = {"nose": (0, 140, 255), "glove": (0, 255, 255), "club": (255, 0, 255)}  # BGR, only to draw
MARKER_NAMES = {"nose": "head", "glove": "grip", "club": "club"}   # name written on the image next to every marker
MIN_MARKER_AREA = 8          # minimum area of a marker [px]
HEAD_RADIUS = 0.06           # pieces of the marker of the head (glasses) closer than this to its centre are joined (fraction of the height)
MAX_HEAD_MOVE = 0.3          # the nose is searched this close to where it was at address (fraction of the height)
MAX_REACH = 0.8              # the glove cannot be further than this from where the nose was at address (fraction of the height)
MAX_HANDS_STEP = 0.5         # between two frames the hands move less than this fraction of the club length (the club head is further)
CLUB_LENGTH_RANGE = (0.6, 1.3)   # distance from the glove to the club head, compared with that distance at address
SEARCH_RADIUS = 60           # maximum distance between the prediction and the detection, per frame [px]
MAX_LOST_FRAMES = 12         # frames without detection before the marker is searched in the whole image
KALMAN_PROCESS_NOISE = 1.0   # larger = the filter follows fast changes of velocity better
TRAIL_LENGTH = 60            # points of the trajectories drawn on the video

# Club shaft (Canny + Hough), used when the club head is out of the image
CANNY_LOW = 50
CANNY_HIGH = 150
HOUGH_THRESHOLD = 25         # minimum number of votes of a segment
HOUGH_MAX_GAP = 10           # maximum gap between points of the same segment [px]
MIN_SHAFT_LENGTH = 50        # minimum length of the segment [px]
MAX_HANDS_DISTANCE = 12      # maximum distance from the hands to the line of the segment [px]
MAX_ANGLE_STEP = 15          # the club cannot turn more than this between two frames [degrees]

# ---------------------------------------------------------------- Detection of the P positions
SMOOTH_SECONDS = 0.025       # window of the moving average applied to the trajectories [s]
MAX_GAP_SECONDS = 0.06       # a marker lost for less than this is interpolated; for longer, it is "not seen"
STILL_SPEED_RATIO = 0.02     # the hands are still below this fraction of their maximum speed
MAX_BACKSWING_SECONDS = 2.0  # the top of the swing is searched this long before the fastest moment
MAX_DOWNSWING_SECONDS = 0.8  # the impact is searched this long after the top of the swing
MAX_IMPACT_DISTANCE = 0.15   # the club head must come back this close to where it was at address (fraction of the height)
POSITIONS = ["P1", "P2", "P4", "P6", "P7"]

# ---------------------------------------------------------------- Live mode
# In real time there are only a few frames per second, so the swing has to be slow. The P positions are found while
# the player moves, and every one is compared with the reference at that moment
LIVE_VIDEO = None            # path of a video used instead of the live camera (only for tests)
# Markers of the live mode: the three of fluorescent pink. The range is wider than PINK because, in front of a bright
# wall, when the marker moves or when it turns away from the light, the camera washes the colour out: the hue is the
# same, with much less saturation (measured in the lab on the tape of the club: 24 to 31 when it is palest)
LIVE_PINK = ((145, 25, 70), (179, 255, 255))
LIVE_MARKERS = {"nose": LIVE_PINK, "glove": LIVE_PINK, "club": LIVE_PINK}
MARKER_JOIN = 40             # blobs closer than this are pieces of the same marker (the frame of the glasses) [px]
# The club turns towards the camera and away from it, and then it is seen shorter than at address (measured in the lab:
# down to half). So in live mode its marker can be closer to the hands than CLUB_LENGTH_RANGE allows
LIVE_CLUB_LENGTH_RANGE = (0.35, 1.3)
ADDRESS_COLUMN = 0.25        # at address the three markers are in a column: maximum sideways distance between them (fraction of the height)
ADDRESS_HANDS = (0.25, 0.85) # and the hands are at this fraction of the way from the head to the marker of the club
MAX_ARM_ANGLE = 50           # a line through the hands closer than this to the direction of the chest is an arm, not the shaft [degrees]
CHEST_DROP = 0.15            # the chest is this far below the marker of the head (fraction of the height)
BACKGROUND_COLOR_MARGIN = 15  # in live mode a marker is not searched closer than this to a place of the background with its colour [px]
LIVE_REFERENCE_FILE = os.path.join(REFERENCE_PATH, "live_reference.json")   # slow swings saved in live mode as reference
LIVE_REFERENCE_SWINGS = 1    # with fewer swings saved, the live mode only shows the positions it finds, without rating them
LIVE_RAW_VIDEO = True        # the frames of the camera, without drawings, are saved in results/<user>/directo.avi
LIVE_STILL_SECONDS = 0.5     # the hands are still if in this time...
LIVE_STILL = 0.02            # ...they move less than this (fraction of the height of the player)
LIVE_ADDRESS_ANGLE = 25      # at address and at impact the club is closer than this to the vertical [degrees]
LIVE_DROP = 0.04             # the top (or the impact) has passed when the hands (or the club head) are this far from it (fraction of the height)
LIVE_MAX_BLIND = 0.7         # a swing where neither the hands nor the club head are seen for longer than this is too fast for the camera: it is not rated [s]
LIVE_MAX_TURN = 30           # ...and so is a swing where the club turns more than this between two frames (measured: 18 in a swing that can be followed, more than 34 in a fast one) [degrees]
LIVE_MAX_LOST = 4            # frames without seeing the hands or the club before asking the player to go slower
# Speed of the club head in live mode. The scale of the image comes from the club at address: the real distance between
# the marker of the hands and the one of the club is known (measured on a pitching wedge of 90.81 cm, where the markers
# take 56 % of its length). With None the speed is not shown
LIVE_MARKER_DISTANCE = 0.51  # [m]
LIVE_SPEED_FRAMES = 3        # the speed is measured between frames at least this far apart, to smooth the noise of the marker

# ---------------------------------------------------------------- Comparison with the reference
K_VERDE = 2.0                # difference below K_VERDE * sigma -> "bien" (green)
K_ROJO = 4.0                 # difference above K_ROJO * sigma -> "mal" (red). In between -> "a mejorar"

# Minimum green tolerance of every kind of measure. The reference player repeats his swing with very little
# variation, and another person cannot be asked to be that close: this is the difference accepted between two people
TOL_MIN = {
    "position": 0.05,        # fraction of the height of the player
    "angle": 10.0,           # degrees
    "tempo": 0.3,            # backswing / downswing ratio
    "hands_speed": 1.0,      # m/s
    "club_speed": 3.0,       # m/s
    "time": 10.0,            # ms
}
FASTER_IS_FINE = ["hands_speed", "club_speed"]   # being faster than the reference is not an error

# Score, from 0 to 10. Every measure gives 1 point inside the green tolerance and loses POINTS_LOSS for every extra
# tolerance (0.5 points at the red limit), down to MIN_POINTS: a very large error subtracts.
# The score is the mean of the points, weighted by the position and by the measure
POINTS_LOSS = 0.5
MIN_POINTS = -1.0
PASS_SCORE = 5.0
# The top of the swing is where the level shows most. The address does not count for the score (anyone can stand
# well before the swing): it is only checked, and the swing starts from it
POSITION_WEIGHTS = {"P1": 0, "P2": 1, "P4": 3, "P6": 1, "P7": 1}
MEASURE_WEIGHTS = {
    "hands_x": 1, "hands_y": 1, "head_x": 1, "head_y": 1,
    "club": 3,                               # how much the club turns
    "sway": 0.5, "tilt": 0.5,                # they come from the silhouette, which is less exact than the stickers
    "tempo": 1, "club_peak": 1,
    "hands_speed": 3, "club_speed": 3,       # the speed is the result of the whole swing
}

# Measures compared in every position (all of them are computed, these are the ones shown)
MEASURES = {
    "P1": ["hands_x", "hands_y", "tilt"],
    "P2": ["hands_x", "hands_y", "head_x", "head_y", "sway", "tilt"],
    "P4": ["hands_x", "hands_y", "head_x", "head_y", "club", "sway", "tilt"],
    "P6": ["hands_x", "hands_y", "head_x", "head_y", "sway", "tilt"],
    "P7": ["hands_x", "hands_y", "head_x", "head_y", "club", "sway", "tilt"],
}
GLOBAL_MEASURES = ["tempo", "hands_speed", "club_speed", "club_peak"]
