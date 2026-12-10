from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Sample:
    key: str
    vector: tuple[float, ...]
    block: str = 'all'

    def __post_init__(self):
        shape = tuple(map(float, self.vector))
        if (not isinstance(self.key, str) or not self.key or not isinstance(self.block, str)
                or not self.block or not 1 <= len(shape) <= 128
                or any(not isfinite(x) or abs(x) > 1e50 for x in shape)):
            raise ValueError('invalid embedding observation')
        object.__setattr__(self, 'vector', shape)
