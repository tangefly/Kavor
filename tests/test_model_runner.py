from kavor.engine.model_runner import ModelRunner


def widths_for(max_blocks: int) -> list[int]:
    return ModelRunner.cuda_graph_block_widths(max_blocks)


def test_block_widths_cover_every_needed_width():
    for max_blocks in (1, 2, 3, 4, 5, 7, 16, 26, 103, 605):
        widths = widths_for(max_blocks)
        assert widths == sorted(widths)
        assert widths[0] >= 1
        assert widths[-1] == max_blocks
        # Replay must find a bucket >= needed for every possible needed width.
        for needed in range(1, max_blocks + 1):
            assert any(w >= needed for w in widths)


def test_block_widths_are_geometric_then_full():
    assert widths_for(605) == [1, 2, 4, 16, 64, 256, 605]
    assert widths_for(103) == [1, 2, 4, 16, 64, 103]
    assert widths_for(26) == [1, 2, 4, 16, 26]
    # Small buckets 1 and 2 are added for short contexts (width 1 skips QSA
    # scoring entirely when the visible groups fit the budget).
    assert widths_for(4) == [1, 2, 4]
    assert widths_for(1) == [1]
