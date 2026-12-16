from .autodetect import detect_data
from .detectors import FormatDetector, register_detector
from .specs import DataSpec

__all__ = ["DataSpec", "detect_data", "FormatDetector", "register_detector"]
