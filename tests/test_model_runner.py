from types import SimpleNamespace

from kavor.engine.model_runner import ModelRunner


def widths_for(max_blocks: int) -> list[int]:
    return ModelRunner.cuda_graph_block_widths(max_blocks)


def test_exact_small_decode_batches_are_model_specific():
    runner = SimpleNamespace(
        plan_bs=20, model=SimpleNamespace(dense_decode_graph_max_bs=16),
        config=SimpleNamespace(max_model_len=66048), cache=SimpleNamespace(block_size=1024),
        cuda_graph_block_widths=ModelRunner.cuda_graph_block_widths,
        fine_cuda_graph_block_widths=ModelRunner.fine_cuda_graph_block_widths,
        max_blocks_for_bs=lambda bs: 65,
    )
    runner.graph_batch_sizes = lambda: ModelRunner.graph_batch_sizes(runner)
    ordinary = ModelRunner.graph_combos(runner)
    generic = ModelRunner.graph_combos(runner, include_exact=False)
    assert [width for bs, width in ordinary if bs == 7] == [2, 4, 16]
    assert (8, 65) in ordinary and (7, 65) not in ordinary
    assert not any(bs == 7 for bs, _ in generic)
    runner.model = SimpleNamespace()
    assert ModelRunner.graph_combos(runner) == generic


def test_decode_graph_falls_back_to_a_wider_batch_for_long_contexts():
    runner = SimpleNamespace(graph_bs=[4, 5, 6, 8], graph_widths_by_bs={
        4: [2, 4, 16, 65], 5: [2, 4, 16], 6: [2, 4, 16], 8: [2, 4, 16, 65],
    })
    assert ModelRunner._decode_graph_key(runner, 5, 3) == (5, 4)
    assert ModelRunner._decode_graph_key(runner, 5, 65) == (8, 65)
    assert ModelRunner._decode_graph_key(runner, 5, 66) is None


def test_direct_offload_keeps_a_fixed_small_decode_shape():
    runner = SimpleNamespace(expert_offload_direct=True, graph_bs=[1, 4, 8, 16],
                             _decode_graph_batch_target=16,
                             graph_widths_by_bs={1: [4, 65], 4: [4, 65],
                                                 8: [4, 65], 16: [4, 16]})
    assert ModelRunner._decode_graph_key(runner, 1, 3) == (16, 4)
    assert ModelRunner._decode_graph_key(runner, 7, 3) == (16, 4)
    assert ModelRunner._decode_graph_key(runner, 16, 3) == (16, 4)
    assert ModelRunner._decode_graph_key(runner, 4, 65) == (4, 65)
    runner._decode_graph_batch_target = 3
    assert ModelRunner._decode_graph_key(runner, 1, 3) == (4, 4)
    runner._decode_graph_batch_target = 1
    assert ModelRunner._decode_graph_key(runner, 1, 3) == (1, 4)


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
