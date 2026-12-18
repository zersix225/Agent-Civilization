import random

from skills.species import SpeciesInterface

class Agent:
    MAX_LIFESPAN = 100

    def __init__(self, name, species: SpeciesInterface, hp, age, current_speed, current_stamina, x=0, y=0):
        self.name = name
        self.species = species

        self.hp = hp
        self.age = age
        self.max_age = random.randint(age + 1, max(age + 1, self.MAX_LIFESPAN))

        self.current_speed = current_speed
        self.current_stamina = current_stamina

        self.x = x
        self.y = y

    def is_alive(self) -> bool:
        return self.age < self.max_age and self.hp > 0

    def move_to(self, world, x, y) -> bool:
        if not world.contains((x, y)):
            return False
        if not self.is_alive() or not self.species.can_walk(world, x, y):
            return False
        self.x, self.y = x, y
        return True