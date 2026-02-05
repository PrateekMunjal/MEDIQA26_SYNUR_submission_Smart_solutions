# runner.py
import fire
import benchmarks
from benchmark_registry import benchmark_registry

from utils import update_config
from configs import io_config, server_config, dataset_config, prompt_config

class Runner:

    def __init__(self):
        pass
 
    def run(self, benchmark:str, **kwargs):
        benchmark = benchmark.lower()
        if benchmark not in benchmark_registry:
            existing_benchs = list(benchmark_registry.keys())
            raise ValueError(f"{benchmark} not found. Following are benchmarks supported: {existing_benchs}")
    
        benchmark_cls = benchmark_registry[benchmark]
        update_config((dataset_config, server_config, prompt_config, io_config), **kwargs)
        benchmark_obj = benchmark_cls(dataset_config, server_config, io_config, prompt_config, **kwargs)

        metrics = benchmark_obj.run()
        for metric_key, metric_value in metrics.items(): 
            print(f"Metric={metric_key}: {metric_value}") 
        
        return metrics

if __name__ == "__main__":
    fire.Fire(Runner)
