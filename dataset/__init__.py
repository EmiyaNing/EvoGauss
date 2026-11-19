from mmengine.registry import Registry
OPENOCC_DATASET = Registry('openocc_dataset')
OPENOCC_DATAWRAPPER = Registry('openocc_datawrapper')
OPENOCC_TRANSFORMS = Registry('openocc_transforms')

from .dataset import NuScenesDataset
from .sparseworld_strict import (NuScenesSparseWorldStrictDataset,
                                 LoadSparseWorldFutureOccupancy)
from .react_world import NuScenesReactWorldDataset
from .transform_3d import *
from .react_image_history import LoadReactImageHistory
from .react_voxel import PrepareReactVoxels
from .mixup import NuScenesMixUpDataset, OccMixUp
from .gt_sampling import GTBoxPaste, InstanceBank
from .sampler import CustomDistributedSampler, DistributedEvalSampler
from .utils import custom_collate_fn_temporal

from torch.utils.data.distributed import DistributedSampler
from torch.utils.data.dataloader import DataLoader
import random
import numpy as np
import torch


def _seed_worker(worker_id, base_seed):
    worker_seed = int(base_seed) + worker_id
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def loader_worker_options(settings):
    """Only pass multiprocessing options when DataLoader has workers."""
    options = dict(num_workers=settings.get('num_workers', 0),
                   pin_memory=settings.get('pin_memory', True))
    if options['num_workers'] > 0:
        for name in ('persistent_workers', 'prefetch_factor', 'multiprocessing_context'):
            if name in settings:
                options[name] = settings[name]
    return options


def get_dataloader(
    train_dataset_config,
    val_dataset_config,
    train_loader,
    val_loader,
    dist=False,
    iter_resume=False,
    train_sampler_config=dict(
        shuffle=True,
        drop_last=True),
    val_sampler_config=dict(
        shuffle=False,
        drop_last=False),
    val_only=False,
    seed=None,
):
    worker_init_fn = None
    generator = None
    if seed is not None:
        from functools import partial
        rank = (torch.distributed.get_rank()
                if torch.distributed.is_available() and torch.distributed.is_initialized()
                else 0)
        worker_base_seed = seed + rank * max(
            train_loader.get('num_workers', 1), val_loader.get('num_workers', 1))
        worker_init_fn = partial(_seed_worker, base_seed=worker_base_seed)
        generator = torch.Generator()
        generator.manual_seed(seed + rank)
    if val_only:
        val_wrapper = OPENOCC_DATASET.build(
            val_dataset_config)

        val_sampler = None
        if dist:
            val_sampler_args = dict(val_sampler_config)
            if seed is not None:
                val_sampler_args.setdefault('seed', seed)
            # No padding/dropping: every validation frame is counted exactly
            # once across ranks (validation metrics are reduced afterwards).
            val_sampler = DistributedEvalSampler(val_wrapper, **val_sampler_args)

        val_dataset_loader = DataLoader(
            dataset=val_wrapper,
            batch_size=val_loader["batch_size"],
            collate_fn=custom_collate_fn_temporal,
            shuffle=False,
            sampler=val_sampler,
            worker_init_fn=worker_init_fn,
            generator=generator,
            **loader_worker_options(val_loader))

        return None, val_dataset_loader

    train_wrapper = OPENOCC_DATASET.build(
        train_dataset_config)
    val_wrapper = OPENOCC_DATASET.build(
        val_dataset_config)

    train_sampler = val_sampler = None
    if dist:
        train_sampler_args = dict(train_sampler_config)
        val_sampler_args = dict(val_sampler_config)
        if seed is not None:
            train_sampler_args.setdefault('seed', seed)
            val_sampler_args.setdefault('seed', seed)
        if iter_resume:
            train_sampler = CustomDistributedSampler(train_wrapper, **train_sampler_args)
        else:
            train_sampler = DistributedSampler(train_wrapper, **train_sampler_args)
        # Validation shards must not repeat the head or drop the tail; the
        # metric aggregators sum per-rank counts after the loop.
        val_sampler = DistributedEvalSampler(val_wrapper, **val_sampler_args)

    train_dataset_loader = DataLoader(
        dataset=train_wrapper,
        batch_size=train_loader["batch_size"],
        collate_fn=custom_collate_fn_temporal,
        shuffle=False if dist else train_loader["shuffle"],
        sampler=train_sampler,
        worker_init_fn=worker_init_fn,
        generator=generator,
        **loader_worker_options(train_loader))
    val_dataset_loader = DataLoader(
        dataset=val_wrapper,
        batch_size=val_loader["batch_size"],
        collate_fn=custom_collate_fn_temporal,
        shuffle=False,
        sampler=val_sampler,
        worker_init_fn=worker_init_fn,
        generator=generator,
        **loader_worker_options(val_loader))

    return train_dataset_loader, val_dataset_loader
