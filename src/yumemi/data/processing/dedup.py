import hashlib

from datasketch import MinHash, MinHashLSH

from yumemi.data.processing.base import scoped, steps
from yumemi.data.processing.reasons import reject
from yumemi.data.records import Record
from yumemi.tracing import tracer

SHINGLE_WORDS = 5


def hash64(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little")


def dedup_key(text: str) -> str:
    return " ".join(text.casefold().split())


@steps.register("exact_dedup")
class ExactDedup:
    name = "exact_dedup"

    def __init__(self) -> None:
        self._seen: set[int] = set()

    def __call__(self, record: Record) -> Record | None:
        key = hash64(dedup_key(record.text))
        if key in self._seen:
            return reject(self.name, "duplicate", record)
        self._seen.add(key)
        tracer().gauge(scoped(f"step.{self.name}.index_size"), len(self._seen))
        return record


@steps.register("near_dedup")
class NearDedup:
    name = "near_dedup"

    def __init__(self, threshold: float = 0.8, num_perm: int = 128, min_words: int = 10):
        self.num_perm = num_perm
        self.min_words = max(min_words, SHINGLE_WORDS)
        self._template = MinHash(num_perm=num_perm)
        self._index = MinHashLSH(threshold=threshold, num_perm=num_perm)
        self._size = 0

    def __call__(self, record: Record) -> Record | None:
        words = record.text.casefold().split()
        if len(words) < self.min_words:
            return record
        signature = MinHash(num_perm=self.num_perm, permutations=self._template.permutations,
                            scheme=self._template.scheme)
        signature.update_batch([" ".join(words[i:i + SHINGLE_WORDS]).encode()
                                for i in range(len(words) - SHINGLE_WORDS + 1)])
        if matches := self._index.query(signature):
            return reject(self.name, "near_duplicate", record, matches=len(matches))
        self._index.insert(self._size, signature, check_duplication=False)
        self._size += 1
        tracer().gauge(scoped(f"step.{self.name}.index_size"), self._size)
        return record
