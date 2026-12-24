"""Ordered cross-role chunk credits released after downstream completion."""

from threading import Condition


class ChunkCredits:
    """Bound committed chunks awaiting an end-to-end consumer ack."""

    def __init__(self, capacity=2):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("credit capacity must be positive")
        self.capacity = capacity
        self.issued = 0
        self.acked = -1
        self.condition = Condition()

    def acquire(self, index, check):
        with self.condition:
            if index != self.issued:
                raise ValueError("chunks must be issued in order")
            while self.issued - self.acked - 1 >= self.capacity:
                check()
                self.condition.wait(.05)
            check()
            self.issued += 1

    def acknowledge(self, index):
        with self.condition:
            if type(index) is not int or index < 0 or index >= self.issued:
                raise ValueError("acknowledgement is outside issued chunks")
            if index <= self.acked:
                return False
            if index != self.acked + 1:
                raise ValueError("consumer acknowledgement skipped a chunk")
            self.acked = index
            self.condition.notify_all()
            return True

    def drain(self, check):
        with self.condition:
            while self.acked + 1 != self.issued:
                check()
                self.condition.wait(.05)
            check()
