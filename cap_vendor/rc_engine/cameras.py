from __future__ import annotations
from .cell import SIDE_FOVY
from .embodiment import WRIST_CAMERA, WRIST_CAMERA_HEIGHT, WRIST_CAMERA_WIDTH
GEMINI_336_SIZE = (WRIST_CAMERA_WIDTH, WRIST_CAMERA_HEIGHT)
SIDE_CAMERA_FOVY = SIDE_FOVY
FRAME_SIZES: dict[str, tuple[int, int]] = {WRIST_CAMERA: GEMINI_336_SIZE, 'left': GEMINI_336_SIZE, 'right': GEMINI_336_SIZE}
CAMERA_SETS: dict[str, tuple[str, ...]] = {'three_view': ('wrist', 'left', 'right')}

def cameras_for(configuration: str) -> tuple[str, ...]:
    try:
        return CAMERA_SETS[configuration]
    except KeyError:
        known = ', '.join(sorted(CAMERA_SETS))
        raise ValueError(f'unknown camera configuration {configuration!r}; expected {known}') from None

def frame_size(camera: str) -> tuple[int, int]:
    return FRAME_SIZES[camera]
