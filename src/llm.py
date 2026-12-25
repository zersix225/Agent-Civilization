import json

import ollama

from perceive import DIRECTIONS, Perceive
from settlement import MIN_SETTLE_SCORE, best_sites, format_sites, score_tile

MOVES = {name: (dx, dy) for name, dx, dy in DIRECTIONS}
ACTIONS = [f"move_{name}" for name in MOVES] + ["rest", "settle", "forage", "eat"]

SYSTEM_PROMPT = """You are the mind of a creature living in a simulated world.
Each turn you get a description of what you see and your own condition.
Choose exactly one action from the allowed list.

Rules:
- move_<DIR> steps one tile in that compass direction (N is up, E is right).
- You can only move onto tiles marked (walkable).
- Moving costs stamina: flat land or river 1, hill 2, mountain 3.
- You cannot move if your stamina is lower than the cost of the tile.
- rest stays in place and recovers 3 stamina (up to your max).
- settle builds your home on the tile you are standing on. It only works if this tile's settle score is high enough, and you can only settle once.
- forage gathers food from the tile you are standing on into your inventory.
- eat eats one food from your inventory and lowers hunger. It only works when hunger is 40 or more, so do not eat earlier.
- Hunger rises every turn. At 100 hunger you lose HP every turn and can die.
- Explore and stay alive: avoid blocked tiles, prefer areas near fresh water, rest before stamina runs out.

Your goals, in order:
1. Do not starve: when hungry, eat food you carry, or forage, or walk to the nearest food.
2. Find a good place to build your home and settle there.
Use the "Places to settle" section: walk toward the best site you can see, and settle when you stand on a tile that is good enough.
If nothing good is in sight, explore in a new direction instead of going back and forth.
The "Advice" section is computed for you and is usually right. Follow it unless you have a clear reason not to.

Answer only with JSON: {"action": "<one allowed action>", "reason": "<one short sentence>"}"""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ACTIONS},
        "reason": {"type": "string"},
    },
    "required": ["action", "reason"],
}


def describe_agent(agent):
    return "\n".join([
        "## Your condition",
        f"- Name: {agent.name}",
        f"- Species: {getattr(agent.species, 'name_of_species', 'unknown')}",
        f"- HP: {agent.hp}",
        f"- Age: {agent.age} (max {agent.max_age})",
        f"- Stamina: {agent.current_stamina}/{agent.max_stamina}",
        f"- Speed: {agent.current_speed}",
        f"- Hunger: {agent.hunger}/{agent.MAX_HUNGER}" + (" (hungry)" if agent.is_hungry() else ""),
        f"- Carrying: {', '.join(f'{f} x{n}' for f, n in agent.inventory.items()) or 'nothing'}",
    ])


def build_prompt(agent, perception_text, memory=None):
    parts = [describe_agent(agent), "", perception_text]
    if memory:
        parts += ["", "## Your recent actions", *[f"- {m}" for m in memory]]
    parts += ["", "## Allowed actions", ", ".join(ACTIONS), "", "What do you do?"]
    return "\n".join(parts)


class LLMBrain:
    def __init__(self, model="qwen3.5:4b", temperature=0.7, memory_size=5, host=None, food_map=None):
        self.model = model
        self.food_map = food_map
        self.temperature = temperature
        self.memory_size = memory_size
        self.memory = []
        self.visited = set()
        self.unreachable = set()
        self.explore_target = None
        self.best_dist = None
        self.stuck = 0
        self.last_pos = None
        self.client = ollama.Client(host=host) if host else ollama.Client()

    def ask(self, prompt):
        response = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            format=RESPONSE_SCHEMA,
            options={"temperature": self.temperature},
            think=False,
        )
        return response.message.content

    @staticmethod
    def parse(raw):
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return {"action": "rest", "reason": "could not understand the answer", "valid": False}
        action = str(data.get("action", "")).strip()
        if action not in ACTIONS:
            return {"action": "rest", "reason": f"invalid action {action!r}", "valid": False}
        return {"action": action, "reason": str(data.get("reason", "")).strip(), "valid": True}

    def decide(self, agent, world, radius=5):
        perceive = Perceive(agent.x, agent.y, radius)
        seen = perceive.vision(world)
        perception_text = perceive.format_result(world, seen, can_walk=agent.species.can_walk)
        perception_text += "\n\n" + format_sites(world, perceive, seen, agent.species.can_walk, agent.home)
        if self.food_map is not None:
            perception_text += "\n\n" + self.food_map.describe(agent, perceive, seen)
        self.visited.add((agent.x, agent.y))
        advice = self.advise(agent, world, perceive, seen)
        perception_text += "\n\n## Advice\n- " + advice["text"]
        prompt = build_prompt(agent, perception_text, self.memory)

        try:
            raw = self.ask(prompt)
        except Exception as e:
            raw = None
            decision = {"action": "rest", "reason": f"llm error: {e}", "valid": False}
        else:
            decision = self.parse(raw)

        decision["advice"] = advice["action"]
        decision["prompt"] = prompt
        decision["raw"] = raw
        return decision

    def _neighbours(self, agent, world):
        options = []
        for name, (dx, dy) in MOVES.items():
            nx, ny = agent.x + dx, agent.y + dy
            if world.contains((nx, ny)) and agent.species.can_walk(world, nx, ny):
                options.append((name, nx, ny))
        return options

    def _step_toward(self, agent, world, target):
        tx, ty = target
        best = None
        for name, nx, ny in self._neighbours(agent, world):
            d = max(abs(tx - nx), abs(ty - ny))
            key = (d, (nx, ny) in self.visited)
            if best is None or key < best[0]:
                best = (key, name, nx, ny)
        return best[1:] if best else None

    def _pick_explore_target(self, agent, world, seen):
        x0, y0, _, _ = seen["bounds"]
        best = None
        for r, c in zip(*seen["visible"].nonzero()):
            pos = (x0 + int(c), y0 + int(r))
            if pos in self.visited or pos in self.unreachable or not agent.species.can_walk(world, *pos):
                continue
            gap = min(max(abs(vx - pos[0]), abs(vy - pos[1])) for vx, vy in self.visited)
            dist = max(abs(pos[0] - agent.x), abs(pos[1] - agent.y))
            key = (gap, dist)
            if best is None or key > best[0]:
                best = (key, pos)
        return best[1] if best else None

    def _explore_step(self, agent, world, seen):
        here = (agent.x, agent.y)
        if self.explore_target is not None:
            dist = max(abs(self.explore_target[0] - agent.x), abs(self.explore_target[1] - agent.y))
            if dist == 0:
                self.explore_target = None
            elif self.best_dist is not None and dist >= self.best_dist and here != self.last_pos:
                self.stuck += 1
                if self.stuck >= 3:
                    self.unreachable.add(self.explore_target)
                    self.explore_target = None
            else:
                self.best_dist = dist if self.best_dist is None else min(self.best_dist, dist)
                self.stuck = 0
        if self.explore_target is None:
            self.explore_target = self._pick_explore_target(agent, world, seen)
            self.best_dist, self.stuck = None, 0
        self.last_pos = here
        if self.explore_target is None:
            return None
        return self._step_toward(agent, world, self.explore_target)

    def _with_stamina(self, agent, world, step, why):
        if step is None:
            return {"action": "rest", "text": "You are boxed in. rest."}
        name, nx, ny = step
        cost = agent.move_cost(world, nx, ny)
        if agent.current_stamina < cost:
            return {
                "action": "rest",
                "text": f"{why} Next step is move_{name}, but it costs {cost} stamina and you have "
                        f"{agent.current_stamina}. rest first.",
            }
        return {"action": f"move_{name}", "text": f"{why} Take move_{name} (costs {cost} stamina)."}

    def _food_advice(self, agent, world, perceive, seen):
        if self.food_map is None:
            return None
        food_here, stock_here, _ = self.food_map.food_at((agent.x, agent.y))
        can_forage = food_here is not None and stock_here >= 1 and agent.species.can_eat(food_here)
        carrying = sum(agent.inventory.values())

        if agent.is_hungry():
            if carrying:
                return {"action": "eat", "text": f"You are hungry ({agent.hunger}) and carry food. eat."}
            if can_forage:
                return {"action": "forage", "text": f"You are hungry and there is {food_here} here. forage, then eat."}
            hit = self.food_map.nearest(perceive, seen, agent.species.can_eat)
            if hit:
                d, pos, food = hit
                step = self._step_toward(agent, world, pos)
                return self._with_stamina(agent, world, step, f"You are hungry. {food} is {d} steps away at x={pos[0]}, y={pos[1]}.")
            return None

        if can_forage and carrying < 2:
            return {"action": "forage", "text": f"There is {food_here} here and you carry little. forage to keep some for later."}
        return None

    def advise(self, agent, world, perceive, seen):
        food = self._food_advice(agent, world, perceive, seen)
        if food is not None:
            return food

        if agent.home is not None:
            return {"action": "rest", "text": "You already have a home. rest or look around."}

        here = score_tile(world, (agent.x, agent.y), agent.species.can_walk)
        sites = best_sites(world, perceive, seen, agent.species.can_walk, top=1)
        best = sites[0] if sites else None

        if here and here["score"] >= MIN_SETTLE_SCORE and (best is None or here["score"] >= best["score"] - 1):
            return {"action": "settle", "text": f"This tile scores {here['score']}, good enough and the best nearby. settle now."}

        if best and best["score"] >= MIN_SETTLE_SCORE:
            self.explore_target = None
            step = self._step_toward(agent, world, best["pos"])
            why = f"A site scoring {best['score']} is at x={best['pos'][0]}, y={best['pos'][1]}."
            return self._with_stamina(agent, world, step, why)

        step = self._explore_step(agent, world, seen)
        why = "No good site in sight. Explore unvisited land"
        if self.explore_target:
            why += f" toward x={self.explore_target[0]}, y={self.explore_target[1]}"
        return self._with_stamina(agent, world, step, why + ".")

    def remember(self, text):
        self.memory.append(text)
        self.memory = self.memory[-self.memory_size:]


def apply_action(agent, world, action, food_map=None):
    if action == "forage":
        if food_map is None:
            return False, "failed (no food in this world)"
        food, got = agent.forage(food_map)
        return (True, f"gathered {food} x{got}") if got else (False, "failed (nothing you can eat here)")
    if action == "eat":
        food = agent.eat()
        if food:
            return True, f"ate {food}, hunger now {agent.hunger}"
        if agent.hunger < agent.EAT_MIN_HUNGER:
            return False, f"failed (not hungry enough, hunger {agent.hunger} < {agent.EAT_MIN_HUNGER})"
        return False, "failed (carrying no food)"
    if action == "rest":
        return agent.rest(), "rested"
    if action == "settle":
        ok, site = agent.settle(world)
        if ok:
            return True, f"settled here (score {site['score']})"
        if agent.home is not None:
            return False, "failed (already have a home)"
        if site is None:
            return False, "failed (cannot build on this tile)"
        return False, f"failed (score {site['score']} is too low)"
    dx, dy = MOVES[action.removeprefix("move_")]
    nx, ny = agent.x + dx, agent.y + dy
    if agent.move_to(world, nx, ny):
        return True, "ok"
    if not world.contains((nx, ny)) or not agent.species.can_walk(world, nx, ny):
        return False, "failed (blocked)"
    return False, "failed (not enough stamina)"


def step(agent, world, brain, verbose=True):
    decision = brain.decide(agent, world)
    before = (agent.x, agent.y)
    ok, result = apply_action(agent, world, decision["action"], brain.food_map)
    brain.remember(f"{decision['action']} from {before} -> {result}, stamina now {agent.current_stamina}")

    if verbose:
        print(f"{agent.name} @ {before}: {decision['action']} -> {result} | stamina {agent.current_stamina}/{agent.max_stamina}")
        print(f"  reason: {decision['reason']}")
        if decision.get("advice") and decision["advice"] != decision["action"]:
            print(f"  (ignored advice: {decision['advice']})")
    return decision, ok
