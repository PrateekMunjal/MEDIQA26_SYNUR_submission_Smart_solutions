benchmark_registry = {}

def register_benchmark(name):
    # Decorator to register a benchmark
    def wrapper(cls):
        benchmark_registry[name.lower()] = cls
        return cls
    return wrapper