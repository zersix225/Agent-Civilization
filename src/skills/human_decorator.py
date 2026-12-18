from .base_decorator import BaseDecorator


class HumanDecorator(BaseDecorator):
    def can_eat(self, food) -> bool:
        return self.inner.can_eat(food)

    def can_walk(self, world, x, y):
        return self.inner.can_walk(world, x, y) and not world.is_ocean((x, y)) and not world.is_high_mountain((x, y))