import random

from food import FORAGE_AMOUNT, NUTRITION
from settlement import MIN_SETTLE_SCORE, score_tile
from skills.species import SpeciesInterface


class Agent:
    MAX_LIFESPAN = 100
    REST_RECOVERY = 3
    MAX_HUNGER = 100
    HUNGRY_AT = 60
    EAT_MIN_HUNGER = 40
    HUNGER_PER_TURN = 2
    STARVE_DAMAGE = 5

    def __init__(self, name, species: SpeciesInterface, hp, age, current_speed, current_stamina, x=0, y=0):
        self.name = name
        self.species = species

        self.hp = hp
        self.age = age
        self.max_age = random.randint(age + 1, max(age + 1, self.MAX_LIFESPAN))

        self.current_speed = current_speed
        self.current_stamina = current_stamina
        self.max_stamina = current_stamina

        self.x = x
        self.y = y

        self.turns_lived = 0
        self.home = None

        self.hunger = 0
        self.inventory = {}

    def is_alive(self) -> bool:
        return self.age < self.max_age and self.hp > 0

    @staticmethod
    def move_cost(world, x, y) -> int:
        if world.is_mountain((x, y)):
            return 3
        if world.is_hill((x, y)):
            return 2
        return 1

    def move_to(self, world, x, y) -> bool:
        if not world.contains((x, y)):
            return False
        if not self.is_alive() or not self.species.can_walk(world, x, y):
            return False
        cost = self.move_cost(world, x, y)
        if self.current_stamina < cost:
            return False
        self.current_stamina -= cost
        self.x, self.y = x, y
        return True

    def rest(self) -> bool:
        if not self.is_alive():
            return False
        self.current_stamina = min(self.max_stamina, self.current_stamina + self.REST_RECOVERY)
        return True

    def settle(self, world):
        if not self.is_alive() or self.home is not None:
            return False, None
        site = score_tile(world, (self.x, self.y), self.species.can_walk)
        if site is None or site["score"] < MIN_SETTLE_SCORE:
            return False, site
        self.home = (self.x, self.y)
        return True, site

    def is_hungry(self) -> bool:
        return self.hunger >= self.HUNGRY_AT

    def forage(self, food_map):
        if not self.is_alive():
            return None, 0
        food, _, _ = food_map.food_at((self.x, self.y))
        if food is None or not self.species.can_eat(food):
            return None, 0
        food, got = food_map.take((self.x, self.y), FORAGE_AMOUNT)
        if got:
            self.inventory[food] = self.inventory.get(food, 0) + got
        return food, got

    def eat(self):
        if not self.is_alive() or self.hunger < self.EAT_MIN_HUNGER:
            return None
        edible = [f for f, n in self.inventory.items() if n > 0 and self.species.can_eat(f)]
        if not edible:
            return None
        food = max(edible, key=lambda f: NUTRITION.get(f, 0))
        self.inventory[food] -= 1
        if self.inventory[food] == 0:
            del self.inventory[food]
        self.hunger = max(0, self.hunger - NUTRITION.get(food, 0))
        return food

    def tick(self, turns_per_year=10):
        self.turns_lived += 1
        self.hunger = min(self.MAX_HUNGER, self.hunger + self.HUNGER_PER_TURN)
        if self.hunger >= self.MAX_HUNGER:
            self.hp = max(0, self.hp - self.STARVE_DAMAGE)
        if self.turns_lived % turns_per_year == 0:
            self.age += 1
