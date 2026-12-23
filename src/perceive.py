import numpy as np

# 8 compass directions as (name, dx, dy). y grows to the south.
DIRECTIONS = [
    ("N", 0, -1), ("NE", 1, -1), ("E", 1, 0), ("SE", 1, 1),
    ("S", 0, 1), ("SW", -1, 1), ("W", -1, 0), ("NW", -1, -1),
]

# Map symbols, checked in this order (first match wins).
TERRAIN_LEGEND = [
    ("~", "ocean"),
    ("o", "lake"),
    ("=", "river"),
    ("^", "high mountain"),
    ("M", "mountain"),
    ("n", "hill"),
    (".", "flat land"),
]

TEMPERATURES = ["polar", "alpine", "boreal", "cool", "warm", "subtropical", "tropical"]
HUMIDITIES = ["superarid", "perarid", "arid", "semiarid", "subhumid", "humid", "perhumid", "superhumid"]


class Perceive:
    def __init__(self, x, y, radius=5):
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


    @staticmethod
    def terrain_at(world, pos):
        """Short terrain word for a world tile (x, y)."""
        x, y = pos
        if world.is_ocean(pos):
            return "ocean"
        if "lake_map" in world.layers and world.layers["lake_map"].data[y, x] > 0:
            return "lake"
        if "river_map" in world.layers and world.layers["river_map"].data[y, x] > 0:
            return "river"
        if world.is_high_mountain(pos):
            return "high mountain"
        if world.is_mountain(pos):
            return "mountain"
        if world.is_hill(pos):
            return "hill"
        return "flat land"

    @staticmethod
    def biome_at(world, pos):
        if "biome" not in world.layers:
            return None
        return str(world.layers["biome"].data[pos[1], pos[0]])

    @staticmethod
    def _first_match(world, pos, names, prefix):
        for name in names:
            check = getattr(world, f"is_{prefix}_{name}", None)
            if check is not None and check(pos):
                return name
        return None

    def climate_at(self, world, pos):
        parts = []
        if "temperature" in world.layers:
            parts.append(self._first_match(world, pos, TEMPERATURES, "temperature"))
        if "humidity" in world.layers:
            parts.append(self._first_match(world, pos, HUMIDITIES, "humidity"))
        return ", ".join(p for p in parts if p) or None

    def describe_tile(self, world, pos):
        terrain = self.terrain_at(world, pos)
        biome = self.biome_at(world, pos)
        if biome and terrain not in ("ocean", "lake") and biome != "ocean":
            return f"{terrain}, {biome}"
        return terrain

    # ------------------------------------------------------------------
    # Text for the LLM
    # ------------------------------------------------------------------

    def _visible_tiles(self, seen):
        x0, y0, _, _ = seen["bounds"]
        for r, c in zip(*np.nonzero(seen["visible"])):
            yield int(r), int(c), x0 + int(c), y0 + int(r)

    def _nearest(self, world, seen, terrains):
        best = None
        for _, _, wx, wy in self._visible_tiles(seen):
            if (wx, wy) == (self.x, self.y):
                continue
            if self.terrain_at(world, (wx, wy)) in terrains:
                d = max(abs(wx - self.x), abs(wy - self.y))  # steps when diagonal moves are allowed
                if best is None or d < best[0]:
                    best = (d, self.direction_to(wx, wy))
        return best

    def direction_to(self, wx, wy):
        dx, dy = wx - self.x, wy - self.y
        ns = "N" if dy < 0 else "S" if dy > 0 else ""
        ew = "E" if dx > 0 else "W" if dx < 0 else ""
        return ns + ew or "here"

    def format_result(self, world, seen, can_walk=None):
        """
        Turn what the agent sees into short, plain text for an LLM.

        can_walk: optional function (world, x, y) -> bool, e.g. agent.species.can_walk.
                  When given, every direction says if the agent can step there.
        """
        x0, y0, x1, y1 = seen["bounds"]
        here = (self.x, self.y)
        lines = []

        lines.append("## Where you are")
        lines.append(f"- Position: x={self.x}, y={self.y}")
        lines.append(f"- Standing on: {self.describe_tile(world, here)}")
        climate = self.climate_at(world, here)
        if climate:
            lines.append(f"- Climate: {climate}")

        for label, terrains in (("fresh water (river/lake)", {"river", "lake"}), ("ocean", {"ocean"})):
            hit = self._nearest(world, seen, terrains)
            if self.terrain_at(world, here) in terrains:
                lines.append(f"- Nearest {label}: you are standing on it")
            elif hit:
                lines.append(f"- Nearest {label}: {hit[0]} step(s) {hit[1]}")
            else:
                lines.append(f"- Nearest {label}: none in sight")
        lines.append("")

        lines.append("## One step away")
        for name, dx, dy in DIRECTIONS:
            nx, ny = self.x + dx, self.y + dy
            if not world.contains((nx, ny)):
                lines.append(f"- {name:<2}: edge of the world (blocked)")
                continue
            text = self.describe_tile(world, (nx, ny))
            if can_walk is not None:
                text += " (walkable)" if can_walk(world, nx, ny) else " (blocked)"
            lines.append(f"- {name:<2}: {text}")
        lines.append("")

        symbol_of = dict((t, s) for s, t in TERRAIN_LEGEND)
        rows, cols = seen["visible"].shape
        grid = [["?"] * cols for _ in range(rows)]
        counts = {}
        for r, c, wx, wy in self._visible_tiles(seen):
            terrain = self.terrain_at(world, (wx, wy))
            grid[r][c] = symbol_of[terrain]
            counts[terrain] = counts.get(terrain, 0) + 1
        ar, ac = seen["agent"]
        grid[ar][ac] = "@"

        lines.append(f"## Map (vision radius {self.radius}, north is up)")
        lines.append("```")
        lines.append("   " + "N".center(cols * 2 - 1))
        mid = rows // 2
        for i, row in enumerate(grid):
            side_l = "W " if i == mid else "  "
            side_r = " E" if i == mid else ""
            lines.append(" " + side_l + " ".join(row) + side_r)
        lines.append("   " + "S".center(cols * 2 - 1))
        lines.append("```")
        legend = ["@ = you", "? = not visible"] + [
            f"{s} = {t}" for s, t in TERRAIN_LEGEND if t in counts
        ]
        lines.append("Legend: " + ", ".join(legend))
        lines.append("")

        if "biome" in world.layers:
            biome_counts = {}
            for _, _, wx, wy in self._visible_tiles(seen):
                if self.terrain_at(world, (wx, wy)) in ("ocean", "lake"):
                    continue
                b = self.biome_at(world, (wx, wy))
                biome_counts[b] = biome_counts.get(b, 0) + 1
            if biome_counts:
                lines.append("## Land biomes in sight")
                for b, n in sorted(biome_counts.items(), key=lambda kv: -kv[1]):
                    lines.append(f"- {b}: {n} tile{'s' if n != 1 else ''}")

        return "\n".join(lines).rstrip()


if __name__ == "__main__":
    from worldengine.model.world import World
    import os

    ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
    world_debug = World.open_protobuf(os.path.join(ROOT_DIR, "../seed1.world"))

    x_t, y_t = world_debug.random_land()

    perceive = Perceive(x_t, y_t)
    seen = perceive.vision(world_debug)

    from skills.base_species import BaseSpecies
    from skills.human_decorator import HumanDecorator

    human = HumanDecorator(BaseSpecies("human"))
    print(perceive.format_result(world_debug, seen, can_walk=human.can_walk))
