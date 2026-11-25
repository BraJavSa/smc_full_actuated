from dataclasses import dataclass


@dataclass(frozen=True)
class CircularObstacle:
    """Circular obstacle represented in the inertial x-y plane."""

    x: float
    y: float
    radius: float
    name: str = ""


# Obstaculos ubicados sobre las trayectorias dentro del espacio de trabajo
# del 70% de la piscina de PlaDyPos:
#   Centro piscina: (-0.5713, -1.2731) m, Semiejes 70%: (1.7602, 1.6902) m
OBSTACLES = (
    CircularObstacle(x=0.784, y=-2.933, radius=0.14, name="buoy_1"),
    CircularObstacle(x=-1.927, y=-2.933, radius=0.12, name="buoy_2"),
)

OBSTACLES_SPIRAL = (
    CircularObstacle(x=-1.114, y=-1.794, radius=0.12, name="buoy_1"),
    CircularObstacle(x=-0.042, y=-0.276, radius=0.14, name="buoy_2"),
)

OBSTACLES_CLOVER = (
    CircularObstacle(x=-0.871, y=-0.152, radius=0.14, name="buoy_1"),
    CircularObstacle(x=-1.451, y=-2.118, radius=0.12, name="buoy_2"),
)

OBSTACLES_BY_TRAJECTORY = {
    "figure_eight": OBSTACLES,
    "spiral": OBSTACLES_SPIRAL,
    "clover": OBSTACLES_CLOVER,
}


def configured_obstacles(enabled=True, obstacles=None, trajectory_type="figure_eight"):
    """Returns the configured obstacle set for the given trajectory, or () if disabled."""
    if not enabled:
        return ()

    if obstacles is not None:
        return tuple(obstacles)

    key = str(trajectory_type).strip().lower()
    return tuple(OBSTACLES_BY_TRAJECTORY.get(key, OBSTACLES))
