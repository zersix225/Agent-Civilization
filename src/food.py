import numpy as np

from perceive import Perceive

BIOME_FOOD = [
    ("rain forest", "fruit", 6),
    ("moist forest", "berries", 5),
    ("wet forest", "berries", 4),
    ("dry forest", "nuts", 3),
    ("steppe", "grain", 4),
    ("woodland", "nuts", 2),
    ("scrub", "roots", 1),
    ("tundra", "lichen", 1),
]

NUTRITION = {
    "fruit": 25,
    "berries": 20,
    "nuts": 30,
    "grain": 30,
    "roots": 15,
    "lichen": 5,
}

REGROW_RATE = 0.05
FORAGE_AMOUNT = 2


def food_for_biome(biome):
    for keyword, food, capacity in BIOME_FOOD:
        if keyword in (biome or ""):
            return food, capacity
    return None, 0


def amount_word(amount, capacity):
    if amount < 1:
        return "none left"
    ratio = amount / capacity
    if ratio >= 0.66:
        return "plenty"
    if ratio >= 0.33:
        return "some"
    return "a little"


class FoodMap:
    def __init__(self, world):
        self.world = world
        h, w = world.size.height, world.size.width
        self.food = np.full((h, w), None, dtype=object)
        self.capacity = np.zeros((h, w), dtype=float)

        if "biome" in world.layers:
            biomes = np.asarray(world.layers["biome"].data)
            for name in np.unique(biomes):
                food, capacity = food_for_biome(str(name))
                if food:
                    mask = biomes == name
                    self.food[mask] = food
                    self.capacity[mask] = capacity

        ocean = np.asarray(world.layers["ocean"].data, dtype=bool)
        self.food[ocean] = None
        self.capacity[ocean] = 0
        self.stock = self.capacity.copy()

    def regrow(self):
        self.stock = np.minimum(self.capacity, self.stock + self.capacity * REGROW_RATE)

    def food_at(self, pos):
        x, y = pos
        return self.food[y, x], self.stock[y, x], self.capacity[y, x]

    def take(self, pos, amount):
        x, y = pos
        food = self.food[y, x]
        got = int(min(amount, np.floor(self.stock[y, x])))
        if food is None or got <= 0:
            return None, 0
        self.stock[y, x] -= got
        return food, got

    def nearest(self, perceive, seen, can_eat):
        x0, y0, _, _ = seen["bounds"]
        best = None
        for r, c in zip(*seen["visible"].nonzero()):
            pos = (x0 + int(c), y0 + int(r))
            food, stock, _ = self.food_at(pos)
            if food is None or stock < 1 or not can_eat(food):
                continue
            d = max(abs(pos[0] - perceive.x), abs(pos[1] - perceive.y))
            if best is None or d < best[0]:
                best = (d, pos, food)
        return best

    def describe(self, agent, perceive, seen):
        lines = ["## Food"]
        here = (agent.x, agent.y)
        food, stock, capacity = self.food_at(here)
        if food is None:
            lines.append("- On this tile: nothing to forage")
        else:
            edible = "" if agent.species.can_eat(food) else " (you cannot eat this)"
            lines.append(f"- On this tile: {food} ({amount_word(stock, capacity)}){edible}")

        hit = self.nearest(perceive, seen, agent.species.can_eat)
        if hit is None:
            lines.append("- Nearest food you can eat: none in sight")
        elif hit[0] == 0:
            lines.append(f"- Nearest food you can eat: here ({hit[2]})")
        else:
            d, (fx, fy), f = hit
            lines.append(f"- Nearest food you can eat: {f}, {d} step{'s' if d > 1 else ''} {perceive.direction_to(fx, fy)} (x={fx}, y={fy})")
        return "\n".join(lines)


if __name__ == "__main__":
    import os

    from worldengine.model.world import World

    ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
    world = World.open_protobuf(os.path.join(ROOT_DIR, "../seed1.world"))
    food_map = FoodMap(world)
    kinds, counts = np.unique(food_map.food[food_map.food != None].astype(str), return_counts=True)
    for k, c in sorted(zip(kinds, counts), key=lambda kv: -kv[1]):
        print(f"{k}: {c} tiles")
