"""Dataset loading: HDF5 episodes/frames, image and video datasets, splits, and Hub downloads."""

from __future__ import annotations

from cleanjepa.data.frames import HDF5FrameDataset
from cleanjepa.data.frozen_cache import (
    FrozenFeatureDataset,
    build_frozen_feature_cache,
    frozen_cache_key,
)
from cleanjepa.data.hub import resolve_data
from cleanjepa.data.pairs import HDF5PairDataset, PairEpochSampler
from cleanjepa.data.trajectory import (
    HDF5TrajectoryDataset,
    episode_groups,
    held_out_episodes,
    split_episodes,
)
from cleanjepa.data.video import (
    HDF5VideoClipDataset,
    SyntheticVideoDataset,
    VideoClipDataset,
    build_video_dataset,
    gpu_video_random_resized_crop,
    load_clip_file,
)
from cleanjepa.data.vision import (
    HFImageDataset,
    HFStreamingImageDataset,
    ImageFolderDataset,
    SyntheticImageDataset,
    WebDatasetImageDataset,
    build_image_dataset,
    gpu_color_jitter,
    gpu_multiview_crop,
    gpu_random_resized_crop,
)

__all__ = [
    "FrozenFeatureDataset",
    "HDF5FrameDataset",
    "HDF5PairDataset",
    "HDF5TrajectoryDataset",
    "HDF5VideoClipDataset",
    "HFImageDataset",
    "HFStreamingImageDataset",
    "ImageFolderDataset",
    "PairEpochSampler",
    "SyntheticImageDataset",
    "SyntheticVideoDataset",
    "VideoClipDataset",
    "WebDatasetImageDataset",
    "build_frozen_feature_cache",
    "build_image_dataset",
    "build_video_dataset",
    "episode_groups",
    "held_out_episodes",
    "frozen_cache_key",
    "gpu_color_jitter",
    "gpu_multiview_crop",
    "gpu_random_resized_crop",
    "gpu_video_random_resized_crop",
    "load_clip_file",
    "resolve_data",
    "split_episodes",
]
