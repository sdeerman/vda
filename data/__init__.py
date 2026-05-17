try:
    from .dataset import VideoDataset
except ModuleNotFoundError:
    VideoDataset = None

from .adapters import get_adapter
from .common import SampleInfo

__all__ = ["VideoDataset", "get_adapter", "SampleInfo"]
