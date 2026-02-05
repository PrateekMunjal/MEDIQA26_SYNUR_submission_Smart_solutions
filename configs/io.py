from dataclasses import dataclass
from typing import Dict, Any, List

@dataclass
class io_config:
    output_path: str = ""
    apply_json_repair: bool = False
    sanity_check: bool = False
    verbose_mode:bool = False
    only_raw_preds: bool = False