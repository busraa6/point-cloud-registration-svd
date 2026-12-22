"""A small point renderer: orthographic projection, depth buffer and shading, in NumPy."""
import numpy as np

BACKGROUND = np.array([15, 22, 32]) / 255
# ten hues of similar lightness, one per scan
COLOURS = np.array([[86, 156, 240], [240, 138, 75], [62, 190, 150], [235, 196, 80], [232, 120, 170],
                    [130, 200, 90], [160, 140, 245], [240, 110, 105], [80, 200, 220], [200, 170, 140]]) / 255


def turn(yaw: float, pitch: float = 0.0) -> np.ndarray:
    """Viewing rotation in degrees: first about the vertical axis, then towards the viewer."""
    a, b = np.radians([yaw, pitch])
    Y = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    X = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return X @ Y


def render(points, normal, colour, view, centre, scale: float, size=(600, 600), radius: int = 2) -> np.ndarray:
    """RGB image in 0..1. `scale` is pixels per millimetre; every point covers a disc of `radius` pixels."""
    width, height = size
    p = (points - centre) @ view.T
    n = normal @ view.T
    light = np.array([-0.35, 0.5, 0.8]) / np.linalg.norm([-0.35, 0.5, 0.8])
    front = n[:, 2] > -0.05                                  # surfaces that face away are not drawn
    p, n, colour = p[front], n[front], np.broadcast_to(colour, points.shape)[front]
    shade = 0.28 + 0.72 * np.clip(n @ light, 0, 1)
    glint = 0.18 * np.clip(n @ (light + [0, 0, 1]) / np.linalg.norm(light + [0, 0, 1]), 0, 1) ** 30
    rgb = np.clip(colour * shade[:, None] + glint[:, None], 0, 1)

    x = np.round(p[:, 0] * scale + width / 2).astype(int)
    y = np.round(height / 2 - p[:, 1] * scale).astype(int)
    depth = np.full(width * height, -np.inf)
    image = np.tile(BACKGROUND, (width * height, 1))
    span = range(-radius, radius + 1)
    order = np.argsort(p[:, 2])                              # far to near, so the nearest point is written last
    x, y, z, rgb = x[order], y[order], p[order, 2], rgb[order]
    for dx in span:
        for dy in span:
            if dx * dx + dy * dy > radius * radius + 0.5:
                continue
            u, v = x + dx, y + dy
            ok = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            cell = v[ok] * width + u[ok]
            layer_z, layer_rgb = np.full(width * height, -np.inf), np.zeros((width * height, 3))
            layer_z[cell], layer_rgb[cell] = z[ok], rgb[ok]
            nearer = layer_z > depth
            depth[nearer], image[nearer] = layer_z[nearer], layer_rgb[nearer]
    return image.reshape(height, width, 3)
