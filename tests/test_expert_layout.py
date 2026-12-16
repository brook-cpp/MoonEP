import pytest

from moonep.expert_layout import ExpertLayout


@pytest.mark.parametrize(
    "E,R",
    [(896, 120), (24, 16), (40, 24), (144, 136), (8, 16), (896, 64)],
)
def test_expert_layout_round_trip(E, R):
    layout = ExpertLayout.create(E, R)
    offsets = layout.offsets()
    assert offsets[0] == 0
    assert offsets[-1] == E
    assert len(offsets) == R + 1
    assert max(map(layout.count, range(R))) == layout.slots
    assert max(map(layout.count, range(R))) - min(map(layout.count, range(R))) <= 1
    for rank in range(R):
        assert offsets[rank] == layout.begin(rank)
        assert offsets[rank + 1] - offsets[rank] == layout.count(rank)
        assert 0 <= layout.count(rank) <= layout.slots
    for expert in range(E):
        owner = layout.owner(expert)
        local = layout.local_index(expert)
        assert 0 <= owner < R
        assert 0 <= local < layout.count(owner)
        assert layout.begin(owner) + local == expert


def test_expert_layout_896_ep120():
    layout = ExpertLayout.create(896, 120)
    assert layout.slots == 8
    assert [layout.count(rank) for rank in range(120)] == [8] * 56 + [7] * 64
    assert layout.owner(895) == 119
    assert layout.local_index(895) == 6
    assert layout.begin(56) == 448


def test_expert_layout_rejects_invalid_shapes():
    with pytest.raises(ValueError):
        ExpertLayout.create(0, 8)
    with pytest.raises(ValueError):
        ExpertLayout.create(8, 0)
