from mmengine.registry import Registry
OPENOCC_LOSS = Registry('openocc_loss')

from .multi_loss import MultiLoss
from .occupancy_loss import OccupancyLoss
from .mixup_occupancy_loss import MixUpOccupancyLoss
from .react_world_loss import ReactWorldLoss
