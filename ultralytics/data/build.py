# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import math
import os
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch.utils.data import Dataset, dataloader, distributed, Sampler

from ultralytics.cfg import IterableSimpleNamespace
from ultralytics.data.dataset import GroundingDataset, YOLODataset, YOLOMultiModalDataset
from ultralytics.data.loaders import (
    LOADERS,
    LoadImagesAndVideos,
    LoadPilAndNumpy,
    LoadScreenshots,
    LoadStreams,
    LoadTensor,
    SourceTypes,
    autocast_list,
)
from ultralytics.data.utils import IMG_FORMATS, VID_FORMATS
from ultralytics.utils import RANK, LOGGER, colorstr
from ultralytics.utils.checks import check_file
from ultralytics.utils.torch_utils import TORCH_2_0


class BalancedDistributedSampler(Sampler):
    """
    A distributed sampler for imbalanced/long-tail object detection datasets.

    This sampler ensures that rare classes are oversampled and frequent classes are
    undersampled during training to achieve a balanced learning process.

    Features:
    1. Rarest-class-first image assignment.
    2. Square-root smoothing for sampling probability.
    3. Global cursor-based deduplication across epochs.
    4. Constant epoch scale matching the original dataset size.
    """

    def __init__(self, dataset, total_epochs: int, batch_size: int, target_size: int = None, shuffle: bool = True):
        """
        Initializes the BalancedDistributedSampler.

        Args:
            dataset (Dataset): The dataset object containing labels and images.
            total_epochs (int): Total number of epochs planned for training.
            batch_size (int): Number of samples per batch.
            target_size (int, optional): Target number of samples per epoch. Defaults to len(dataset).
            shuffle (bool, optional): Whether to shuffle indices within each epoch. Defaults to True.
        """
        self.dataset = dataset
        self.total_epochs = total_epochs
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.labels = dataset.labels
        self.target_size = target_size or len(dataset)

        self.img_to_class, self.class_to_imgs, self.class_counts = self._parse_and_assign_classes()
        self.class_sample_counts = self._compute_balanced_counts()
        self.global_plan = self._generate_global_plan()
        self.current_epoch = 0

        # Log the strategy summary only on the main process
        if RANK in {-1, 0}:
            self._log_summary()

    def _parse_and_assign_classes(self) -> tuple:
        """
        Scans labels to calculate global class frequencies and assigns each image to its rarest class.

        Returns:
            img_to_class (dict): Mapping of image index to its assigned rarest class ID.
            class_to_imgs (dict): Mapping of class ID to a list of image indices.
            global_class_counts (dict): Frequency count of each class across the dataset.
        """
        global_class_counts = {}

        for label in self.labels:
            classes = label["cls"].reshape(-1).tolist()
            for c in classes:
                c_int = int(c)
                global_class_counts[c_int] = global_class_counts.get(c_int, 0) + 1

        if not global_class_counts:
            return {}, {0: list(range(len(self.dataset)))}, {0: 1}

        class_to_imgs = {}
        img_to_class = {}

        for img_idx, label in enumerate(self.labels):
            classes = label["cls"].reshape(-1).tolist()
            rarest_class = -1 if not classes else int(min(classes, key=lambda c: global_class_counts[int(c)]))

            if rarest_class not in class_to_imgs:
                class_to_imgs[rarest_class] = []

            class_to_imgs[rarest_class].append(img_idx)
            img_to_class[img_idx] = rarest_class

        return img_to_class, class_to_imgs, global_class_counts

    def _compute_balanced_counts(self) -> dict:
        """
        Computes the target sampling count for each class using square-root smoothing.

        Returns:
            target_counts (dict): Mapping of class ID to its target sample count per epoch.
        """
        smoothed_counts = {c: math.sqrt(len(imgs)) for c, imgs in self.class_to_imgs.items()}
        total_smoothed = sum(smoothed_counts.values())

        target_counts = {}
        accumulated = 0
        classes = list(smoothed_counts.keys())

        for i, c in enumerate(classes):
            if i == len(classes) - 1:
                target_counts[c] = self.target_size - accumulated
            else:
                count = int(round((smoothed_counts[c] / total_smoothed) * self.target_size))
                target_counts[c] = count
                accumulated += count

        return target_counts

    def _generate_global_plan(self) -> list:
        """
        Generates the global sampling index plan across all epochs.

        Returns:
            plan (list): A list of lists, where each sublist contains image indices for a specific epoch.
        """
        plan = []
        class_queues = {cls_id: random.sample(imgs, len(imgs)) for cls_id, imgs in self.class_to_imgs.items()}
        class_cursors = {cls_id: 0 for cls_id in self.class_to_imgs.keys()}

        for _ in range(self.total_epochs):
            epoch_indices = []

            for cls_id, count in self.class_sample_counts.items():
                for _ in range(count):
                    queue = class_queues[cls_id]
                    cursor = class_cursors[cls_id]

                    epoch_indices.append(queue[cursor])
                    class_cursors[cls_id] += 1

                    if class_cursors[cls_id] >= len(queue):
                        random.shuffle(queue)
                        class_queues[cls_id] = queue
                        class_cursors[cls_id] = 0

            if self.shuffle:
                random.shuffle(epoch_indices)
            plan.append(epoch_indices)

        return plan

    def set_epoch(self, epoch: int):
        """
        Updates the current epoch for the sampler.

        Args:
            epoch (int): The current epoch number.
        """
        self.current_epoch = epoch

    def _log_summary(self):
        """Logs a formatted summary table of the balanced sampling strategy using Ultralytics LOGGER."""
        LOGGER.info(colorstr("bold", "\n🚀 Balanced Sampler: ") + "Global class-balanced sampling enabled!")
        LOGGER.info(f"Planned Epochs: {self.total_epochs} | Target Size per Epoch: {self.target_size}")

        # Format table header
        header = f"{'Class ID':<10} | {'Original Imgs':<15} | {'Target Samples':<15} | {'Ratio':<15}"
        LOGGER.info("-" * len(header))
        LOGGER.info(header)
        LOGGER.info("-" * len(header))

        for cls_id in sorted(self.class_counts.keys()):
            orig_count = len(self.class_to_imgs.get(cls_id, []))
            target_count = self.class_sample_counts.get(cls_id, 0)
            ratio = target_count / orig_count if orig_count > 0 else 0.0

            ratio_str = f"{ratio:.2f}x"
            if ratio > 1.0:
                ratio_str += " (Over)"
            elif ratio < 1.0 and orig_count > 0:
                ratio_str += " (Under)"

            LOGGER.info(f"{cls_id:<10} | {orig_count:<15} | {target_count:<15} | {ratio_str:<15}")

        LOGGER.info("-" * len(header) + "\n")

    def __iter__(self):
        """Returns an iterator over the indices for the current epoch, sliced for DDP if applicable."""
        current_indices = self.global_plan[self.current_epoch]

        if dist.is_available() and dist.is_initialized():
            world_size = dist.get_world_size()
            rank = dist.get_rank()
            current_indices = current_indices[rank::world_size]

        return iter(current_indices)

    def __len__(self) -> int:
        """Returns the number of samples yielded by this sampler per epoch."""
        if dist.is_available() and dist.is_initialized():
            return math.ceil(self.target_size / dist.get_world_size())
        return self.target_size


class InfiniteDataLoader(dataloader.DataLoader):
    """DataLoader that reuses workers for infinite iteration.

    This dataloader extends the PyTorch DataLoader to provide infinite recycling of workers, which improves efficiency
    for training loops that need to iterate through the dataset multiple times without recreating workers.

    Attributes:
        batch_sampler (_RepeatSampler): A sampler that repeats indefinitely.
        iterator (Iterator): The iterator from the parent DataLoader.

    Methods:
        __len__: Return the length of the batch sampler's sampler.
        __iter__: Yield batches from the underlying iterator.
        __del__: Ensure workers are properly terminated.
        reset: Reset the iterator, useful when modifying dataset settings during training.

    Examples:
        Create an infinite DataLoader for training
        >>> dataset = YOLODataset(...)
        >>> dataloader = InfiniteDataLoader(dataset, batch_size=16, shuffle=True)
        >>> for batch in dataloader:  # Infinite iteration
        >>>     train_step(batch)
    """

    def __init__(self, *args: Any, **kwargs: Any):
        """Initialize the InfiniteDataLoader with the same arguments as DataLoader."""
        if not TORCH_2_0:
            kwargs.pop("prefetch_factor", None)  # not supported by earlier versions
        super().__init__(*args, **kwargs)
        object.__setattr__(self, "batch_sampler", _RepeatSampler(self.batch_sampler))
        self.iterator = super().__iter__()

    def __len__(self) -> int:
        """Return the length of the batch sampler's sampler."""
        return len(self.batch_sampler.sampler)

    def __iter__(self) -> Iterator:
        """Create an iterator that yields indefinitely from the underlying iterator."""
        for _ in range(len(self)):
            yield next(self.iterator)

    def __del__(self):
        """Ensure that workers are properly terminated when the DataLoader is deleted."""
        try:
            if not hasattr(self.iterator, "_workers"):
                return
            for w in self.iterator._workers:  # force terminate
                if w.is_alive():
                    w.terminate()
            self.iterator._shutdown_workers()  # cleanup
        except Exception:
            pass

    def reset(self):
        """Reset the iterator to allow modifications to the dataset during training."""
        self.iterator = self._get_iterator()


class _RepeatSampler:
    """Sampler that repeats forever for infinite iteration.

    This sampler wraps another sampler and yields its contents indefinitely, allowing for infinite iteration over a
    dataset without recreating the sampler.

    Attributes:
        sampler (torch.utils.data.Sampler): The sampler to repeat.
    """

    def __init__(self, sampler: Any):
        """Initialize the _RepeatSampler with a sampler to repeat indefinitely."""
        self.sampler = sampler

    def __iter__(self) -> Iterator:
        """Iterate over the sampler indefinitely, yielding its contents."""
        while True:
            yield from iter(self.sampler)


class ContiguousDistributedSampler(torch.utils.data.Sampler):
    """Distributed sampler that assigns contiguous batch-aligned chunks of the dataset to each GPU.

    Unlike PyTorch's DistributedSampler which distributes samples in a round-robin fashion (GPU 0 gets indices
    [0,2,4,...], GPU 1 gets [1,3,5,...]), this sampler gives each GPU contiguous batches of the dataset (GPU 0 gets
    batches [0,1,2,...], GPU 1 gets batches [k,k+1,...], etc.). This preserves any ordering or grouping in the original
    dataset, which is critical when samples are organized by similarity (e.g., images sorted by size to enable efficient
    batching without padding when using rect=True).

    The sampler handles uneven batch counts by distributing remainder batches to the first few ranks, ensuring all
    samples are covered exactly once across all GPUs.

    Args:
        dataset (Dataset): Dataset to sample from. Must implement __len__.
        num_replicas (int, optional): Number of distributed processes. Defaults to world size.
        batch_size (int, optional): Batch size used by dataloader. Defaults to dataset.batch_size or 1.
        rank (int, optional): Rank of current process. Defaults to current rank.
        shuffle (bool, optional): Whether to shuffle indices within each rank's chunk. Defaults to False. When True,
            shuffling is deterministic and controlled by set_epoch() for reproducibility.

    Examples:
        >>> # For validation with size-grouped images
        >>> sampler = ContiguousDistributedSampler(val_dataset, batch_size=32, shuffle=False)
        >>> loader = DataLoader(val_dataset, batch_size=32, sampler=sampler)
        >>> # For training with shuffling
        >>> sampler = ContiguousDistributedSampler(train_dataset, batch_size=32, shuffle=True)
        >>> for epoch in range(num_epochs):
        ...     sampler.set_epoch(epoch)
        ...     for batch in loader:
        ...         ...
    """

    def __init__(
        self,
        dataset: Dataset,
        num_replicas: int | None = None,
        batch_size: int | None = None,
        rank: int | None = None,
        shuffle: bool = False,
    ) -> None:
        """Initialize the sampler with dataset and distributed training parameters."""
        if num_replicas is None:
            num_replicas = dist.get_world_size() if dist.is_initialized() else 1
        if rank is None:
            rank = dist.get_rank() if dist.is_initialized() else 0
        if batch_size is None:
            batch_size = getattr(dataset, "batch_size", 1)

        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.shuffle = shuffle
        self.total_size = len(dataset)
        # ensure all ranks have a sample if batch size >= total size; degenerates to round-robin sampler
        self.batch_size = 1 if batch_size >= self.total_size else batch_size
        self.num_batches = math.ceil(self.total_size / self.batch_size)

    def _get_rank_indices(self) -> tuple[int, int]:
        """Calculate the start and end sample indices for this rank."""
        # Calculate which batches this rank handles
        batches_per_rank_base = self.num_batches // self.num_replicas
        remainder = self.num_batches % self.num_replicas

        # This rank gets an extra batch if rank < remainder
        batches_for_this_rank = batches_per_rank_base + (1 if self.rank < remainder else 0)

        # Calculate starting batch: base position + number of extra batches given to earlier ranks
        start_batch = self.rank * batches_per_rank_base + min(self.rank, remainder)
        end_batch = start_batch + batches_for_this_rank

        # Convert batch indices to sample indices
        start_idx = start_batch * self.batch_size
        end_idx = min(end_batch * self.batch_size, self.total_size)

        return start_idx, end_idx

    def __iter__(self) -> Iterator:
        """Generate indices for this rank's contiguous chunk of the dataset."""
        start_idx, end_idx = self._get_rank_indices()
        indices = list(range(start_idx, end_idx))

        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.epoch)
            indices = [indices[i] for i in torch.randperm(len(indices), generator=g).tolist()]

        return iter(indices)

    def __len__(self) -> int:
        """Return the number of samples in this rank's chunk."""
        start_idx, end_idx = self._get_rank_indices()
        return end_idx - start_idx

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch for this sampler to ensure different shuffling patterns across epochs.

        Args:
            epoch (int): Epoch number to use as the random seed for shuffling.
        """
        self.epoch = epoch


def seed_worker(worker_id: int) -> None:
    """Set dataloader worker seed for reproducibility across worker processes."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_yolo_dataset(
    cfg: IterableSimpleNamespace,
    img_path: str,
    batch: int,
    data: dict[str, Any],
    mode: str = "train",
    rect: bool = False,
    stride: int = 32,
    multi_modal: bool = False,
) -> Dataset:
    """Build and return a YOLO dataset based on configuration parameters."""
    dataset = YOLOMultiModalDataset if multi_modal else YOLODataset
    return dataset(
        img_path=img_path,
        imgsz=cfg.imgsz,
        batch_size=batch,
        augment=mode == "train",  # augmentation
        hyp=cfg,  # TODO: probably add a get_hyps_from_cfg function
        rect=cfg.rect or rect,  # rectangular batches
        cache=cfg.cache or None,
        single_cls=cfg.single_cls or False,
        stride=stride,
        pad=0.0 if mode == "train" else 0.5,
        prefix=colorstr(f"{mode}: "),
        task=cfg.task,
        classes=cfg.classes,
        data=data,
        fraction=cfg.fraction if mode == "train" else 1.0,
    )


def build_grounding(
    cfg: IterableSimpleNamespace,
    img_path: str,
    json_file: str,
    batch: int,
    mode: str = "train",
    rect: bool = False,
    stride: int = 32,
    max_samples: int = 80,
) -> Dataset:
    """Build and return a GroundingDataset based on configuration parameters."""
    return GroundingDataset(
        img_path=img_path,
        json_file=json_file,
        max_samples=max_samples,
        imgsz=cfg.imgsz,
        batch_size=batch,
        augment=mode == "train",  # augmentation
        hyp=cfg,  # TODO: probably add a get_hyps_from_cfg function
        rect=cfg.rect or rect,  # rectangular batches
        cache=cfg.cache or None,
        single_cls=cfg.single_cls or False,
        stride=stride,
        pad=0.0 if mode == "train" else 0.5,
        prefix=colorstr(f"{mode}: "),
        task=cfg.task,
        classes=cfg.classes,
        fraction=cfg.fraction if mode == "train" else 1.0,
    )


def build_dataloader(
    dataset,
    batch: int,
    workers: int,
    shuffle: bool = True,
    rank: int = -1,
    drop_last: bool = False,
    pin_memory: bool = True,
) -> InfiniteDataLoader:
    """Create and return an InfiniteDataLoader for training or validation.

    Args:
        dataset (Dataset): Dataset to load data from.
        batch (int): Batch size for the dataloader.
        workers (int): Number of worker processes for data loading.
        shuffle (bool, optional): Whether to shuffle the dataset.
        rank (int, optional): Process rank in distributed training. -1 for single-GPU training.
        drop_last (bool, optional): Whether to drop the last incomplete batch.
        pin_memory (bool, optional): Whether to use pinned memory for dataloader.

    Returns:
        (InfiniteDataLoader): A dataloader that can be used for training or validation.

    Examples:
        Create a dataloader for training
        >>> dataset = YOLODataset(...)
        >>> dataloader = build_dataloader(dataset, batch=16, workers=4, shuffle=True)
    """
    batch = min(batch, len(dataset))
    nd = torch.cuda.device_count()  # number of CUDA devices
    nw = min(os.cpu_count() // max(nd, 1), workers)  # number of workers

    is_train = shuffle
    use_longtail = getattr(dataset, "data", {}).get("longtail", False)

    if is_train and use_longtail:
        # Check if dataset has args before attempting to access epochs to prevent AttributeError
        total_epochs = getattr(getattr(dataset, "args", None), "epochs", 100)
        sampler = BalancedDistributedSampler(
            dataset=dataset,
            total_epochs=total_epochs,
            batch_size=batch,
            shuffle=True
        )
        shuffle = False
    else:
        sampler = None if rank == -1 else distributed.DistributedSampler(dataset, shuffle=shuffle)

    generator = torch.Generator()
    generator.manual_seed(6148914691236517205 + RANK)
    return InfiniteDataLoader(
        dataset=dataset,
        batch_size=batch,
        shuffle=shuffle and sampler is None,
        num_workers=nw,
        sampler=sampler,
        pin_memory=nd > 0 and pin_memory,
        collate_fn=getattr(dataset, "collate_fn", None),
        worker_init_fn=seed_worker,
        generator=generator,
    )


def check_source(
    source: str | int | Path | list | tuple | np.ndarray | Image.Image | torch.Tensor,
) -> tuple[Any, bool, bool, bool, bool, bool]:
    """Check the type of input source and return corresponding flag values.

    Args:
        source (str | int | Path | list | tuple | np.ndarray | PIL.Image | torch.Tensor): The input source to check.

    Returns:
        source (str | int | Path | list | tuple | np.ndarray | PIL.Image | torch.Tensor): The processed source.
        webcam (bool): Whether the source is a webcam.
        screenshot (bool): Whether the source is a screenshot.
        from_img (bool): Whether the source is an image or list of images.
        in_memory (bool): Whether the source is an in-memory object.
        tensor (bool): Whether the source is a torch.Tensor.

    Examples:
        Check a file path source
        >>> source, webcam, screenshot, from_img, in_memory, tensor = check_source("image.jpg")

        Check a webcam source
        >>> source, webcam, screenshot, from_img, in_memory, tensor = check_source(0)
    """
    webcam, screenshot, from_img, in_memory, tensor = False, False, False, False, False
    if isinstance(source, (str, int, Path)):  # int for local usb camera
        source = str(source)
        source_lower = source.lower()
        is_url = source_lower.startswith(("https://", "http://", "rtsp://", "rtmp://", "tcp://"))
        is_file = (urlsplit(source_lower).path if is_url else source_lower).rpartition(".")[-1] in (
            IMG_FORMATS | VID_FORMATS
        )
        webcam = source.isnumeric() or source.endswith(".streams") or (is_url and not is_file)
        screenshot = source_lower == "screen"
        if is_url and is_file:
            source = check_file(source)  # download
    elif isinstance(source, LOADERS):
        in_memory = True
    elif isinstance(source, (list, tuple)):
        source = autocast_list(source)  # convert all list elements to PIL or np arrays
        from_img = True
    elif isinstance(source, (Image.Image, np.ndarray)):
        from_img = True
    elif isinstance(source, torch.Tensor):
        tensor = True
    else:
        raise TypeError("Unsupported image type. For supported types see https://docs.ultralytics.com/modes/predict")

    return source, webcam, screenshot, from_img, in_memory, tensor


def load_inference_source(
    source: str | int | Path | list | tuple | np.ndarray | Image.Image | torch.Tensor,
    batch: int = 1,
    vid_stride: int = 1,
    buffer: bool = False,
    channels: int = 3,
):
    """Load an inference source for object detection and apply necessary transformations.

    Args:
        source (str | int | Path | list | tuple | np.ndarray | PIL.Image | torch.Tensor): The input source for
            inference.
        batch (int, optional): Batch size for dataloaders.
        vid_stride (int, optional): The frame interval for video sources.
        buffer (bool, optional): Whether stream frames will be buffered.
        channels (int, optional): The number of input channels for the model.

    Returns:
        (Dataset): A dataset object for the specified input source with attached source_type attribute.

    Examples:
        Load an image source for inference
        >>> dataset = load_inference_source("image.jpg", batch=1)

        Load a video stream source
        >>> dataset = load_inference_source("rtsp://example.com/stream", vid_stride=2)
    """
    source, stream, screenshot, from_img, in_memory, tensor = check_source(source)
    source_type = source.source_type if in_memory else SourceTypes(stream, screenshot, from_img, tensor)

    # DataLoader
    if tensor:
        dataset = LoadTensor(source)
    elif in_memory:
        dataset = source
    elif stream:
        dataset = LoadStreams(source, vid_stride=vid_stride, buffer=buffer, channels=channels)
    elif screenshot:
        dataset = LoadScreenshots(source, channels=channels)
    elif from_img:
        dataset = LoadPilAndNumpy(source, channels=channels)
    else:
        dataset = LoadImagesAndVideos(source, batch=batch, vid_stride=vid_stride, channels=channels)

    # Attach source types to the dataset
    setattr(dataset, "source_type", source_type)

    return dataset