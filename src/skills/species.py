from abc import ABC, abstractmethod

class SpeciesInterface(ABC):
    @abstractmethod
    def can_walk(self, world, x, y) -> bool: ...

    @abstractmethod
    def can_eat(self, food) -> bool: ...