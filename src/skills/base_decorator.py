from .species import SpeciesInterface


class BaseDecorator(SpeciesInterface):
    def __init__(self, inner: SpeciesInterface):
        self.inner = inner

    def can_walk(self, world, x, y):
        return self.inner.can_walk(world, x, y)

    def can_eat(self, food) -> bool:
        return self.inner.can_eat(food)