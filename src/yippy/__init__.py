"""Yield input packages: the images of a coronagraph, read, written and served."""

from ._version import __version__
from .datasets import Archive, cache_dir, fetch_yip, list_yips, yip_exists, yip_info
from .from_optics import write_optics
from .header import lod_inscribed_to_circumscribed
from .image_table import ImageTable
from .interpolation import SincOptions
from .package import YIPPackage, open_yip
from .writer import write_yip

__all__ = [
    "Archive",
    "ImageTable",
    "SincOptions",
    "YIPPackage",
    "__version__",
    "cache_dir",
    "fetch_yip",
    "list_yips",
    "lod_inscribed_to_circumscribed",
    "open_yip",
    "write_optics",
    "write_yip",
    "yip_exists",
    "yip_info",
]
