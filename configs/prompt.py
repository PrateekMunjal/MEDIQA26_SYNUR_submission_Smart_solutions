from dataclasses import dataclass
from typing import Dict, Any, List

@dataclass
class prompt_config:
    type: str = "test"
    benchmark: str = "Name of benchmark"
    apply_icl: bool = False
    n_icl_samples: int = 5

    question_keyword = "Problem"
    prompt_len_frac = 1.0

    sys_prompt_keyword = "system"