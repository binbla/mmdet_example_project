from mmdet.registry import DATASETS
from mmdet.datasets.coco import CocoDataset


@DATASETS.register_module()
class DiverseWeatherDataset(CocoDataset):
    """Dataset for Diverse Weather Conditions based on COCO format."""

    METAINFO = {
        'classes': ('person', 'truck', 'rider', 'bus', 'bicycle', 'motorcycle', 'car'),
        'palette': [
            (220, 20, 60),  # person
            (0, 0, 142),  # truck
            (0, 0, 230),  # rider
            (106, 0, 228),  # bus
            (0, 60, 100),  # bicycle
            (0, 80, 100),  # motorcycle
            (0, 0, 192)  # car
        ]
    }
