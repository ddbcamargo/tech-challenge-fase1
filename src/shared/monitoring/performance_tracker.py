import time
from types import TracebackType
from typing import Self


class PerformanceTracker:
    def __init__(self) -> None:
        self.start_time = 0.0
        self.elapsed_ms = 0.0

    def __enter__(self) -> Self:
        self.start_time = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.elapsed_ms = (time.perf_counter() - self.start_time) * 1000