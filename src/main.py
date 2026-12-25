import argparse
import os

from worldengine.model.world import World

from agent import Agent
from food import FoodMap
from llm import LLMBrain, step
from skills.base_species import BaseSpecies
from skills.human_decorator import HumanDecorator

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    parser = argparse.ArgumentParser(description="Run an LLM-driven agent in a worldengine world.")
    parser.add_argument("--world", default=os.path.join(ROOT_DIR, "../seed1.world"))
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--turns", type=int, default=20)
    parser.add_argument("--turns-per-year", type=int, default=10)
    parser.add_argument("--show-prompt", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    return parser.parse_args()


def run(world, agent, brain, turns, turns_per_year, show_prompt=False, keep_going=False, food_map=None):
    print(f"world size: {world.width}x{world.height}")
    print(f"{agent.name} starts at ({agent.x}, {agent.y}), age {agent.age}/{agent.max_age}, "
          f"stamina {agent.current_stamina}/{agent.max_stamina}")
    print()

    path = [(agent.x, agent.y)]
    invalid = 0

    for turn in range(1, turns + 1):
        if not agent.is_alive():
            print(f"{agent.name} died at age {agent.age} on turn {turn}.")
            break

        print(f"--- turn {turn} ---")
        decision, _ = step(agent, world, brain)
        if show_prompt:
            print(decision["prompt"])
            print(f"raw: {decision['raw']}")
        if not decision["valid"]:
            invalid += 1

        agent.tick(turns_per_year)
        if food_map is not None:
            food_map.regrow()
        path.append((agent.x, agent.y))

        if agent.home is not None and not keep_going:
            print(f"{agent.name} settled at {agent.home} on turn {turn}.")
            break

    print()
    print("=== summary ===")
    print(f"turns lived: {agent.turns_lived}, alive: {agent.is_alive()}")
    print(f"final position: ({agent.x}, {agent.y}), age {agent.age}/{agent.max_age}, "
          f"stamina {agent.current_stamina}/{agent.max_stamina}")
    print(f"unique tiles visited: {len(set(path))}")
    print(f"hp: {agent.hp}, hunger: {agent.hunger}/{agent.MAX_HUNGER}, carrying: {agent.inventory or 'nothing'}")
    print(f"home: {agent.home if agent.home else 'not settled'}")
    print(f"invalid LLM answers: {invalid}")
    return path


if __name__ == "__main__":
    args = parse_args()
    world = World.open_protobuf(args.world)

    x, y = world.random_land()
    agent = Agent(
        name="Alice",
        species=HumanDecorator(BaseSpecies("human")),
        hp=100,
        age=20,
        current_speed=50,
        current_stamina=10,
        x=int(x),
        y=int(y),
    )

    food_map = FoodMap(world)
    brain = LLMBrain(model=args.model, food_map=food_map)
    run(world, agent, brain, args.turns, args.turns_per_year, args.show_prompt, args.keep_going, food_map)
