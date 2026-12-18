from .species import SpeciesInterface


class BaseSpecies(SpeciesInterface):
    def __init__(self, name_of_species):
        self.name_of_species = name_of_species

    def can_walk(self, world, x, y):
        return not world.layers["ocean"].data[y, x]

    def can_eat(self, food) -> bool:
        return False
