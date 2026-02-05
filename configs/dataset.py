from dataclasses import dataclass, field
from typing import Dict, Any, List

@dataclass
class dataset_config:
    dataset_id: str = "some_dataset_id"
    split: str = "test"
    path: str = "path to local dataset"
