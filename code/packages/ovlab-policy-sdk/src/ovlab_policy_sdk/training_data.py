"""Reproducible index batching for a prepared, ordered dataset manifest."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import itertools
import random
from typing import Iterator, Mapping

from ovlab_core.artifact_identity import SHA256_RE, canonical_json


BATCH_PLAN_SCHEMA = "ovlab.training-batch-plan/v1"
BATCH_CURSOR_SCHEMA = "ovlab.training-batch-cursor/v1"
PYTHON_SAMPLER = "python-shuffle/v1"
TORCH_SAMPLER = "torch-dataloader/v1"


@dataclass(frozen=True, slots=True)
class TrainingBatchCursor:
    """The next batch to consume, in zero-based epoch and batch coordinates."""

    plan_sha256: str
    epoch: int
    batch: int

    def document(self) -> dict[str, object]:
        return {
            "schema_version": BATCH_CURSOR_SCHEMA,
            "plan_sha256": self.plan_sha256,
            "epoch": self.epoch,
            "batch": self.batch,
        }


@dataclass(frozen=True, slots=True)
class TrainingBatchPlan:
    """Bind index ordering to the identity of the plugin's prepared dataset.

    The manifest must identify the ordered index-to-sample mapping. Iterating
    batches leaves the cursor alone, including when a loader prefetches them.
    """

    manifest_sha256: str
    sample_count: int
    batch_size: int
    seed: int
    shuffle: bool = True
    drop_last: bool = False
    sampler: str = PYTHON_SAMPLER
    sha256: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.manifest_sha256, str) or not SHA256_RE.fullmatch(self.manifest_sha256):
            raise ValueError("manifest_sha256 must identify the ordered dataset manifest")
        if type(self.sample_count) is not int or self.sample_count < 1:
            raise ValueError("sample_count must be a positive integer")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if type(self.shuffle) is not bool or type(self.drop_last) is not bool:
            raise ValueError("shuffle and drop_last must be booleans")
        if self.sampler not in (PYTHON_SAMPLER, TORCH_SAMPLER):
            raise ValueError("unsupported training sampler")
        if self.sampler == TORCH_SAMPLER and self.seed >= 2**64:
            raise ValueError("torch-dataloader seed must fit an unsigned 64-bit integer")
        if self.batches_per_epoch == 0:
            raise ValueError("drop_last would discard the entire dataset")
        object.__setattr__(self, "sha256", hashlib.sha256(canonical_json(self.document())).hexdigest())

    def document(self) -> dict[str, object]:
        return {
            "schema_version": BATCH_PLAN_SCHEMA,
            "manifest_sha256": self.manifest_sha256,
            "sample_count": self.sample_count,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "shuffle": self.shuffle,
            "drop_last": self.drop_last,
            # Preserve the identity of existing Python-shuffle cursors.
            **({"sampler": self.sampler} if self.sampler != PYTHON_SAMPLER else {}),
        }

    @property
    def batches_per_epoch(self) -> int:
        full_batches, remainder = divmod(self.sample_count, self.batch_size)
        return full_batches + int(bool(remainder) and not self.drop_last)

    def start(self) -> TrainingBatchCursor:
        return TrainingBatchCursor(self.sha256, 0, 0)

    def restore(self, document: Mapping[str, object]) -> TrainingBatchCursor:
        if (
            not isinstance(document, Mapping)
            or set(document) != {"schema_version", "plan_sha256", "epoch", "batch"}
            or document["schema_version"] != BATCH_CURSOR_SCHEMA
        ):
            raise ValueError("unsupported training batch cursor")
        plan_hash, epoch, batch = document["plan_sha256"], document["epoch"], document["batch"]
        if type(plan_hash) is not str or type(epoch) is not int or type(batch) is not int:
            raise ValueError("invalid training batch cursor fields")
        cursor = TrainingBatchCursor(plan_hash, epoch, batch)
        self._validate_cursor(cursor)
        return cursor

    def _validate_cursor(self, cursor: TrainingBatchCursor) -> None:
        if not isinstance(cursor, TrainingBatchCursor) or cursor.plan_sha256 != self.sha256:
            raise ValueError("training batch cursor belongs to a different batch plan")
        if (
            type(cursor.epoch) is not int or cursor.epoch < 0
            or type(cursor.batch) is not int or not 0 <= cursor.batch < self.batches_per_epoch
        ):
            raise ValueError("training batch cursor is outside the batch plan")

    def batches(self, cursor: TrainingBatchCursor) -> Iterator[tuple[int, ...]]:
        """Yield the remaining batches in the current epoch without consuming them."""
        self._validate_cursor(cursor)
        yield from itertools.islice(self.repeating_batches(cursor), self.batches_per_epoch - cursor.batch)

    def _python_epoch(self, cursor: TrainingBatchCursor) -> Iterator[tuple[int, ...]]:
        indices: range | list[int] = range(self.sample_count)
        if self.shuffle:
            indices = list(indices)
            epoch_seed = f"{BATCH_PLAN_SCHEMA}:{self.seed}:{cursor.epoch}"
            random.Random(epoch_seed).shuffle(indices)
        limit = min(self.sample_count, self.batches_per_epoch * self.batch_size)
        for offset in range(cursor.batch * self.batch_size, limit, self.batch_size):
            yield tuple(indices[offset:min(offset + self.batch_size, limit)])

    def repeating_batches(self, cursor: TrainingBatchCursor) -> Iterator[tuple[int, ...]]:
        """Stream indices across epochs, independently of prefetch and global RNGs.

        Torch's DataLoader draws a worker base seed even with zero workers.
        Replay the real loader over integer indices so both that draw and the
        sampler's end-of-epoch draws match the pinned PyTorch runtime. A resume
        skips only integer batches once, without decoding any historical data.
        """
        self._validate_cursor(cursor)
        if self.sampler == TORCH_SAMPLER:
            import torch

            loader = torch.utils.data.DataLoader(
                range(self.sample_count), batch_size=self.batch_size, shuffle=self.shuffle,
                drop_last=self.drop_last, num_workers=0, collate_fn=tuple,
                generator=torch.Generator().manual_seed(self.seed),
            )
            for _ in range(cursor.epoch):
                for _ in loader:
                    pass
            yield from itertools.islice(loader, cursor.batch, None)
            while True:
                yield from loader
        while True:
            yield from self._python_epoch(cursor)
            cursor = self.advance(cursor, self.batches_per_epoch - cursor.batch)

    def advance(self, cursor: TrainingBatchCursor, consumed_batches: int) -> TrainingBatchCursor:
        """Advance a cursor by committed batches, rolling over at epoch boundaries."""
        self._validate_cursor(cursor)
        if type(consumed_batches) is not int or consumed_batches < 0:
            raise ValueError("consumed_batches must be a nonnegative integer")
        epochs, batch = divmod(cursor.batch + consumed_batches, self.batches_per_epoch)
        return TrainingBatchCursor(self.sha256, cursor.epoch + epochs, batch)
