"""AsyncEngine 分发路径:合并单步多序列回调,保持队列协议与顺序。"""

import asyncio
from types import SimpleNamespace

from kavor.engine.async_engine import AsyncEngine, RequestState


def _bare_engine():
    engine = object.__new__(AsyncEngine)
    engine.loop = None
    engine.tracker = {}
    engine._cursors = {}
    return engine


def test_push_many_delivers_all_items_in_order():
    async def run():
        engine = _bare_engine()
        engine.loop = asyncio.get_running_loop()
        q1, q2 = asyncio.Queue(), asyncio.Queue()
        engine._push_many([
            (q1, ("delta", [1])),
            (q1, ("finish", "stop")),
            (q1, None),
            (q2, ("delta", [2])),
            (q2, None),
        ])
        await asyncio.sleep(0)
        items1 = [q1.get_nowait() for _ in range(3)]
        items2 = [q2.get_nowait() for _ in range(2)]
        return items1, items2

    items1, items2 = asyncio.run(run())
    assert items1 == [("delta", [1]), ("finish", "stop"), None]
    assert items2 == [("delta", [2]), None]


def test_dispatch_running_and_finished_batch():
    engine = _bare_engine()
    q = asyncio.Queue()
    engine.tracker[1] = RequestState("r1", q, max_tokens=4)
    engine._cursors[1] = 0
    seq = SimpleNamespace(
        seq_id=1, num_prompt_tokens=2, num_completion_tokens=2,
        token_ids=[10, 11, 12, 13])
    engine.engine = SimpleNamespace(
        scheduler=SimpleNamespace(running=[seq]))
    deliveries = []
    engine._dispatch_running(deliveries)
    assert deliveries == [(q, ("delta", [12, 13]))]
    assert engine._cursors[1] == 2

    deliveries = []
    engine._dispatch_finished(
        [(1, [12, 13, 14, 15, 16, 17], 7)], deliveries)
    assert deliveries == [
        (q, ("delta", [14, 15, 16, 17])),
        (q, ("stats", {"cached_tokens": 7})),
        (q, ("finish", "length")),
        (q, None),
    ]
    assert 1 not in engine.tracker
    assert 1 not in engine._cursors
