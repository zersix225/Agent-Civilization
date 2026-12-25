from perceive import HUMIDITIES, TEMPERATURES, Perceive

MIN_SETTLE_SCORE = 8
WATER_SEARCH_RADIUS = 3
DIVERSITY_RADIUS = 2

UNBUILDABLE = {"ocean", "lake", "river", "high mountain"}

TERRAIN_SCORE = {"flat land": 3, "hill": 1, "mountain": -3}

TEMPERATURE_SCORE = {
    "polar": -4, "alpine": -3, "boreal": -1, "cool": 2,
    "warm": 3, "subtropical": 2, "tropical": 1,
}

HUMIDITY_SCORE = {
    "superarid": -4, "perarid": -3, "arid": -1, "semiarid": 1,
    "subhumid": 2, "humid": 2, "perhumid": 0, "superhumid": -1,
}

BIOME_KEYWORDS = [
    ("rain forest", 0, "dense rain forest"),
    ("moist forest", 2, "forest for wood and game"),
    ("wet forest", 1, "forest for wood"),
    ("dry forest", 1, "forest for wood"),
    ("steppe", 2, "grassland good for farming"),
    ("woodland", 1, "open woodland"),
    ("scrub", -1, "poor scrubland"),
    ("tundra", -3, "cold tundra"),
    ("desert", -4, "desert"),
    ("ice", -5, "ice"),
]


def _label(world, pos, names, prefix):
    return Perceive._first_match(world, pos, names, prefix)


def _nearest_fresh_water(world, pos):
    x, y = pos
    best = None
    for dy in range(-WATER_SEARCH_RADIUS, WATER_SEARCH_RADIUS + 1):
        for dx in range(-WATER_SEARCH_RADIUS, WATER_SEARCH_RADIUS + 1):
            nx, ny = x + dx, y + dy
            if (dx, dy) == (0, 0) or not world.contains((nx, ny)):
                continue
            if Perceive.terrain_at(world, (nx, ny)) in ("river", "lake"):
                d = max(abs(dx), abs(dy))
                if best is None or d < best:
                    best = d
    return best


def _touches_ocean(world, pos):
    return any(world.is_ocean(p) for p in world.tiles_around(pos, radius=1))


def _land_biomes_around(world, pos):
    biomes = set()
    for p in world.tiles_around(pos, radius=DIVERSITY_RADIUS) + [pos]:
        if Perceive.terrain_at(world, p) not in ("ocean", "lake"):
            b = Perceive.biome_at(world, p)
            if b:
                biomes.add(b)
    return biomes


def score_tile(world, pos, can_walk=None):
    if not world.contains(pos):
        return None
    terrain = Perceive.terrain_at(world, pos)
    if terrain in UNBUILDABLE:
        return None
    if can_walk is not None and not can_walk(world, pos[0], pos[1]):
        return None

    score = 0
    pros, cons = [], []

    t = TERRAIN_SCORE.get(terrain, 0)
    score += t
    if t > 0:
        pros.append(terrain)
    elif t < 0:
        cons.append(terrain)

    water = _nearest_fresh_water(world, pos)
    if water is None:
        score -= 3
        cons.append("no fresh water within 3 steps")
    else:
        w = {1: 5, 2: 3, 3: 2}[water]
        score += w
        pros.append(f"fresh water {water} step{'s' if water > 1 else ''} away")

    if _touches_ocean(world, pos):
        score += 1
        pros.append("on the coast")

    temperature = _label(world, pos, TEMPERATURES, "temperature")
    if temperature:
        v = TEMPERATURE_SCORE[temperature]
        score += v
        if v > 0:
            pros.append(f"{temperature} climate")
        elif v < 0:
            cons.append(f"{temperature} climate")

    humidity = _label(world, pos, HUMIDITIES, "humidity")
    if humidity:
        v = HUMIDITY_SCORE[humidity]
        score += v
        if v > 0:
            pros.append(f"{humidity} air")
        elif v < 0:
            cons.append(f"{humidity} air")

    biome = Perceive.biome_at(world, pos) or ""
    for keyword, v, text in BIOME_KEYWORDS:
        if keyword in biome:
            score += v
            if v > 0:
                pros.append(text)
            elif v < 0:
                cons.append(text)
            break

    variety = len(_land_biomes_around(world, pos)) - 1
    if variety > 0:
        bonus = min(variety, 2)
        score += bonus
        pros.append(f"{variety + 1} biomes nearby")

    return {"pos": pos, "score": score, "pros": pros, "cons": cons, "terrain": terrain, "biome": biome}


def rate(score):
    if score >= 14:
        return "excellent"
    if score >= MIN_SETTLE_SCORE + 2:
        return "good"
    if score >= MIN_SETTLE_SCORE:
        return "acceptable"
    if score >= 3:
        return "poor"
    return "bad"


def best_sites(world, perceive, seen, can_walk=None, top=3):
    x0, y0, _, _ = seen["bounds"]
    sites = []
    for r, c in zip(*seen["visible"].nonzero()):
        pos = (x0 + int(c), y0 + int(r))
        if pos == (perceive.x, perceive.y):
            continue
        result = score_tile(world, pos, can_walk)
        if result is not None:
            sites.append(result)
    sites.sort(key=lambda s: (-s["score"], max(abs(s["pos"][0] - perceive.x), abs(s["pos"][1] - perceive.y))))
    return sites[:top]


def _site_line(perceive, site):
    x, y = site["pos"]
    dist = max(abs(x - perceive.x), abs(y - perceive.y))
    where = "here" if dist == 0 else f"{dist} step{'s' if dist > 1 else ''} {perceive.direction_to(x, y)}"
    text = f"{where} (x={x}, y={y}): score {site['score']} ({rate(site['score'])})"
    if site["pros"]:
        text += f"; good: {', '.join(site['pros'])}"
    if site["cons"]:
        text += f"; bad: {', '.join(site['cons'])}"
    return text


def format_sites(world, perceive, seen, can_walk=None, home=None):
    lines = ["## Places to settle"]
    if home is not None:
        lines.append(f"- You already have a home at x={home[0]}, y={home[1]}.")
        return "\n".join(lines)

    lines.append(f"- You need a score of at least {MIN_SETTLE_SCORE} to settle.")
    here = score_tile(world, (perceive.x, perceive.y), can_walk)
    if here is None:
        lines.append("- This tile: cannot build here")
    else:
        lines.append(f"- This tile: {_site_line(perceive, here)}")

    sites = best_sites(world, perceive, seen, can_walk)
    if not sites:
        lines.append("- No buildable land in sight.")
    for i, site in enumerate(sites, 1):
        lines.append(f"- Best #{i}: {_site_line(perceive, site)}")
    return "\n".join(lines)
