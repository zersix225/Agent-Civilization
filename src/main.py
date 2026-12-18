import os
from worldengine.model.world import World
from agent import Agent
from skills.base_species import BaseSpecies
from skills.human_decorator import HumanDecorator

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
world = World.open_protobuf(os.path.join(ROOT_DIR, "../seed1.world"))

if __name__ == "__main__":
    print(f"world size: {world.width}x{world.height}")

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

    print(f"{agent.name} starts at ({agent.x}, {agent.y})")
    print(f"max age: {agent.max_age}, age: {agent.age}, is_alive: {agent.is_alive()}")
    print(f"can move: {agent.move_to(world, x, y)}")

