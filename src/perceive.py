import numpy as np

class Perceive:
    def __init__ (self, x, y, radius=5):
        self.x, self.y = int(x), int(y)
        self.radius = radius

    def vision(self, world):
        h = world.size.height
        w = world.size.width

        y0, y1 = max(0, self.y - self.radius), min(h, self.y + self.radius + 1)
        x0, x1 = max(0, self.x - self.radius), min(w, self.x + self.radius + 1)

        yy, xx = np.mgrid[y0:y1, x0:x1]
        visible = (xx - self.x) ** 2 + (yy - self.y) ** 2 <= self.radius ** 2

        view = {
            name: np.ma.masked_array(np.asarray(layer.data)[y0:y1, x0:x1], mask=~visible)
            for name, layer in world.layers.items()
        }
        return {"bounds": (x0, y0, x1, y1), "visible": visible, "layers": view, "agent": (self.y - y0, self.x - x0)}


if __name__ == "__main__":
    from worldengine.model.world import World
    import os

    ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
    world_debug = World.open_protobuf(os.path.join(ROOT_DIR, "../seed1.world"))

    x_t, y_t = world_debug.random_land()

    perceive = Perceive(x_t, y_t)
    seen = perceive.vision(world_debug)
    row, col = seen["agent"]

    for name, layer in seen["layers"].items():
        print(f"---------- {name} ----------\n")
        grid = layer.astype(object).filled(".")
        grid[row, col] = "@"
        for r in grid:
            print(" ".join(f"{v!s:>5}" for v in r))
        print()