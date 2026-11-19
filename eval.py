"""Evaluation entry point for EvoGauss.

Loads a trained world checkpoint, runs the frozen-perception + forecasting
forward pass on the validation split and reports the current/future occupancy
metrics, planning L2 and the optional open-loop collision rate through
``misc.react_world_metric.ReactWorldMetric``.

Usage::

    python eval.py --py-config configs/EvoGauss.py \
        --resume-from out/EvoGauss/epoch_5.pth --work-dir out/EvoGauss_eval
"""
import argparse
import os
import os.path as osp
from pathlib import Path
import re
import subprocess
import sys
import time

import torch
import torch.distributed as dist

from mmengine import Config
from mmengine.runner import set_random_seed
from mmengine.logging import MMLogger
from mmseg.models import build_segmentor

import warnings
warnings.filterwarnings("ignore")


def _format_gaussianformer_log(message):
    """Format one log line like the MMEngine logs used in this project."""
    timestamp = time.strftime('%Y/%m/%d %H:%M:%S', time.localtime())
    return f'{timestamp} - mmengine - INFO - {message}'


def _append_gaussianformer_log(log_file, message):
    """Append one or more plain-text messages in GaussianFormer log format."""
    if not log_file:
        return
    log_path = Path(log_file).expanduser().resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('a', encoding='utf-8') as stream:
        for line in str(message).splitlines():
            stream.write(_format_gaussianformer_log(line) + '\n')


def make_eval_separator(epoch_label):
    """Build the visible boundary between checkpoint evaluation results."""
    label = str(epoch_label)
    if label.isdigit():
        title = f'Epoch {label}'
    else:
        title = f'Checkpoint {label}'
    return f'-------------------- {title} --------------------'


def _make_unique_log_path(work_dir, suffix):
    """Choose a timestamped log path without overwriting an older run."""
    directory = Path(work_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    candidate = directory / f'{timestamp}_{suffix}.log'
    collision = 1
    while candidate.exists():
        candidate = directory / f'{timestamp}_{suffix}_{collision}.log'
        collision += 1
    return candidate


def _checkpoint_sort_key(path):
    """Natural filename order, e.g. epoch_2.pth before epoch_10.pth."""
    return tuple((1, int(part)) if part.isdigit() else (0, part.lower())
                 for part in re.split(r'(\d+)', path.name))


def discover_eval_checkpoints(work_dir):
    """Return every direct ``*.pth`` child of work_dir in stable order."""
    directory = Path(work_dir).expanduser().resolve()
    if not directory.is_dir():
        raise NotADirectoryError(f'--work-dir is not a directory: {directory}')
    checkpoints = sorted(
        (path for path in directory.glob('*.pth') if path.is_file()),
        key=_checkpoint_sort_key)
    if not checkpoints:
        raise FileNotFoundError(f'No .pth checkpoints found in --work-dir: {directory}')
    return checkpoints


def checkpoint_epoch_label(checkpoint):
    """Extract the epoch number from a conventional checkpoint filename."""
    stem = Path(checkpoint).stem
    match = re.search(r'(?:^|[_-])epoch[_-]?(\d+)(?:[_-]|$)', stem,
                      flags=re.IGNORECASE)
    return match.group(1) if match else stem


def select_eval_checkpoints(checkpoints, start_from=None):
    """Select checkpoints at or after ``start_from`` for eval-all."""
    if start_from is None:
        return list(checkpoints)
    if start_from < 0:
        raise ValueError('--start-from must be zero or greater')
    selected = []
    for checkpoint in checkpoints:
        epoch_label = checkpoint_epoch_label(checkpoint)
        if epoch_label.isdigit() and int(epoch_label) >= start_from:
            selected.append(checkpoint)
    if not selected:
        raise FileNotFoundError(
            f'No epoch checkpoint at or after --start-from {start_from}')
    return selected


def make_eval_all_log_path(work_dir):
    """Choose a unique aggregate log path without overwriting an older run."""
    return _make_unique_log_path(work_dir, 'eval_all')


def run_eval_all(args):
    """Run the existing evaluation entry point once for every checkpoint."""
    if args.resume_from:
        raise ValueError('--eval-all and --resume-from cannot be used together')
    checkpoints = select_eval_checkpoints(
        discover_eval_checkpoints(args.work_dir),
        getattr(args, 'start_from', None))
    root = Path(__file__).resolve().parent
    log_file = make_eval_all_log_path(args.work_dir)
    common = [
        sys.executable, str(Path(__file__).resolve()),
        '--py-config', str(Path(args.py_config).expanduser().resolve()),
        '--work-dir', str(Path(args.work_dir).expanduser().resolve()),
        '--eval-log-file', str(log_file),
    ]
    if args.seed is not None:
        common += ['--seed', str(args.seed)]

    print(f'[eval_all] Found {len(checkpoints)} checkpoints in '
          f'{Path(args.work_dir).expanduser().resolve()}', flush=True)
    for index, checkpoint in enumerate(checkpoints, start=1):
        command = common + [
            '--resume-from', str(checkpoint),
            '--eval-tag', checkpoint.stem,
            '--eval-epoch', checkpoint_epoch_label(checkpoint),
        ]
        if index > 1:
            command.append('--skip-config-log')
        print(f'\n[eval_all] [{index}/{len(checkpoints)}] Evaluating '
              f'{checkpoint.name}', flush=True)
        subprocess.run(command, cwd=root, check=True, env=os.environ.copy())
    print(f'\n[eval_all] Completed {len(checkpoints)} checkpoints.', flush=True)
    print(f'[eval_all] Results saved to {log_file}', flush=True)


def pass_print(*args, **kwargs):
    pass


def get_occ3d_eval_mask_name(cfg):
    mask_name = cfg.get('occ3d_eval_mask', None)
    if mask_name is not None:
        return mask_name
    return 'camera' if cfg.get('eval_mask_flag', True) else 'none'


def main(local_rank, args):
    # load config
    cfg = Config.fromfile(args.py_config)
    cfg.work_dir = args.work_dir
    # global settings (strict SparseWorld records seed 17 in checkpoint meta)
    seed = cfg.get('seed', 42) if args.seed is None else args.seed
    set_random_seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    # init DDP
    if args.gpus > 1:
        distributed = True
        ip = os.environ.get("MASTER_ADDR", "127.0.0.1")
        port = os.environ.get("MASTER_PORT", "20507")
        hosts = int(os.environ.get("WORLD_SIZE", 1))  # number of nodes
        rank = int(os.environ.get("RANK", 0))  # node id
        gpus = torch.cuda.device_count()  # gpus per node
        print(f"tcp://{ip}:{port}")
        dist.init_process_group(
            backend="nccl", init_method=f"tcp://{ip}:{port}",
            world_size=hosts * gpus, rank=rank * gpus + local_rank)
        world_size = dist.get_world_size()
        cfg.gpu_ids = range(world_size)
        torch.cuda.set_device(local_rank)

        if local_rank != 0:
            import builtins
            builtins.print = pass_print
    else:
        distributed = False
        world_size = 1

    writer = None
    os.makedirs(args.work_dir, exist_ok=True)
    shared_log_file = getattr(args, 'eval_log_file', '')
    if shared_log_file:
        log_file = str(Path(shared_log_file).expanduser().resolve())
        log_mode = 'a'
    else:
        timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
        eval_tag = re.sub(r'[^A-Za-z0-9_.-]+', '_', args.eval_tag).strip('_.')
        log_suffix = f'_{eval_tag}' if eval_tag else ''
        log_file = osp.join(args.work_dir, f'{timestamp}{log_suffix}.log')
        log_mode = 'w'
    logger = MMLogger('selfocc', log_file=log_file, file_mode=log_mode)
    MMLogger._instance_dict['selfocc'] = logger
    if not getattr(args, 'skip_config_log', False):
        logger.info(f'Config:\n{cfg.pretty_text}')
    eval_epoch = getattr(args, 'eval_epoch', '')
    if eval_epoch:
        logger.info(make_eval_separator(eval_epoch))

    # build model
    import model  # noqa: F401  (registers the segmentor/lifter/encoder/head)
    from dataset import get_dataloader
    from dataset.utils import move_batch_to_device

    my_model = build_segmentor(cfg.model)
    my_model.init_weights()
    n_parameters = sum(p.numel() for p in my_model.parameters() if p.requires_grad)
    logger.info(f'Number of params: {n_parameters}')
    if distributed:
        if cfg.get('syncBN', True):
            my_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(my_model)
            logger.info('converted sync bn.')

        find_unused_parameters = cfg.get('find_unused_parameters', False)
        ddp_model_module = torch.nn.parallel.DistributedDataParallel
        my_model = ddp_model_module(
            my_model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False,
            find_unused_parameters=find_unused_parameters)
        raw_model = my_model.module
    else:
        my_model = my_model.cuda()
        raw_model = my_model
    logger.info('done ddp model')

    train_dataset_loader, val_dataset_loader = get_dataloader(
        cfg.train_dataset_config,
        cfg.val_dataset_config,
        cfg.train_loader,
        cfg.val_loader,
        dist=distributed,
        val_only=True,
        seed=cfg.get('dataloader_seed', None))

    # resume and load
    cfg.resume_from = ''
    if osp.exists(osp.join(args.work_dir, 'latest.pth')):
        cfg.resume_from = osp.join(args.work_dir, 'latest.pth')
    if args.resume_from:
        cfg.resume_from = args.resume_from

    logger.info('resume from: ' + cfg.resume_from)
    logger.info('work dir: ' + args.work_dir)

    if cfg.resume_from and osp.exists(cfg.resume_from):
        map_location = 'cpu'
        ckpt = torch.load(cfg.resume_from, map_location=map_location)
        raw_model.load_state_dict(ckpt.get("state_dict", ckpt), strict=True)
        print('successfully resumed.')
    elif cfg.load_from:
        ckpt = torch.load(cfg.load_from, map_location='cpu')
        state_dict = ckpt.get('state_dict', ckpt)
        print(raw_model.load_state_dict(
            state_dict, strict=cfg.get('strict_load', False)))

    print_freq = cfg.print_freq
    if not cfg.get('react_world_eval', False):
        raise NotImplementedError(
            'EvoGauss evaluation expects react_world_eval=True; the only '
            'supported readout is the React world metric')
    from misc.react_world_metric import ReactWorldMetric
    # ``occ3d_eval_mask`` applies to the current frame and to each future
    # target frame's own mask; 'none' keeps the original full-volume score.
    strict_metric = ReactWorldMetric(
        mask=get_occ3d_eval_mask_name(cfg),
        collision=cfg.get('react_world_collision', 'none'))

    my_model.eval()
    os.environ['eval'] = 'true'

    with torch.no_grad():
        for i_iter_val, data in enumerate(val_dataset_loader):
            data = move_batch_to_device(
                data, 'cuda', non_blocking=cfg.get('non_blocking_transfer', False))
            input_imgs = data.pop('img')
            result_dict = my_model(imgs=input_imgs, metas=data)
            strict_metric.add_batch(result_dict, data)
            if i_iter_val % print_freq == 0 and local_rank == 0:
                logger.info('[EVAL] Iter %5d'%(i_iter_val))

    strict_metric.synchronize(torch.device('cuda', torch.cuda.current_device()))
    eval_results = strict_metric.results()
    logger.info(eval_results)

    if writer is not None:
        writer.close()


if __name__ == '__main__':
    # Evaluation settings
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--py-config', default='configs/EvoGauss.py')
    parser.add_argument('--work-dir', type=str, default='./out/EvoGauss_eval')
    parser.add_argument('--resume-from', type=str, default='')
    parser.add_argument('--eval-all', '--eval_all', dest='eval_all',
                        action='store_true',
                        help='sequentially evaluate every direct *.pth file in --work-dir')
    parser.add_argument('--start-from', type=int, default=None,
                        help='in --eval-all mode, evaluate epochs at or after this number')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--eval-tag', type=str, default='', help=argparse.SUPPRESS)
    parser.add_argument('--eval-log-file', type=str, default='', help=argparse.SUPPRESS)
    parser.add_argument('--eval-epoch', type=str, default='', help=argparse.SUPPRESS)
    parser.add_argument('--skip-config-log', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.start_from is not None and not args.eval_all:
        parser.error('--start-from can only be used together with --eval-all')
    if args.start_from is not None and args.start_from < 0:
        parser.error('--start-from must be zero or greater')

    ngpus = torch.cuda.device_count()
    args.gpus = ngpus
    print(args)

    if args.eval_all:
        run_eval_all(args)
        raise SystemExit(0)

    if ngpus > 1:
        torch.multiprocessing.spawn(main, args=(args,), nprocs=ngpus)
    else:
        main(0, args)
