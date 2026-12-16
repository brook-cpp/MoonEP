from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ExpertLayout:
    E: int
    R: int
    base: int
    remainder: int
    slots: int

    @classmethod
    def create(cls, E: int, R: int) -> "ExpertLayout":
        if not isinstance(E, int) or not isinstance(R, int) or E <= 0 or R <= 0:
            raise ValueError(f"E and R must be positive integers, got E={E}, R={R}")
        base, remainder = divmod(E, R)
        return cls(E, R, base, remainder, base + int(remainder != 0))

    def begin(self, rank: int) -> int:
        if not 0 <= rank <= self.R:
            raise ValueError(f"rank must be in [0, {self.R}], got {rank}")
        return rank * self.base + min(rank, self.remainder)

    def count(self, rank: int) -> int:
        if not 0 <= rank < self.R:
            raise ValueError(f"rank must be in [0, {self.R}), got {rank}")
        return self.base + int(rank < self.remainder)

    def owner(self, expert: int) -> int:
        if not 0 <= expert < self.E:
            raise ValueError(f"expert must be in [0, {self.E}), got {expert}")
        if self.remainder == 0:
            return expert // self.base
        wide_count = self.base + 1
        split = wide_count * self.remainder
        if expert < split:
            return expert // wide_count
        if self.base == 0:
            return expert
        return self.remainder + (expert - split) // self.base

    def local_index(self, expert: int) -> int:
        owner = self.owner(expert)
        return expert - self.begin(owner)

    def offsets(self) -> tuple[int, ...]:
        return tuple(self.begin(rank) for rank in range(self.R + 1))
