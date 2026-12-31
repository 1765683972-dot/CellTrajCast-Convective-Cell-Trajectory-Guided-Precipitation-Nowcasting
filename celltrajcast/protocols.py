"""Dataset conventions for 5 observed and 20 forecast radar fields."""

from dataclasses import dataclass

HISTORY = 5
LEADS = 20
SIZE = 256


@dataclass(frozen=True)
class Protocol:
    """Thresholds apply after multiplying a normalized field by scale."""

    scale: int
    minutes: int
    thresholds: tuple[int, ...]
    area_thresholds: tuple[int, ...]


PROTOCOLS = {
    "shanghai": Protocol(90, 6, (20, 30, 35, 40), (35, 40)),
    "sevir": Protocol(255, 5, (16, 74, 133, 160, 181, 219), (160, 181, 219)),
}
