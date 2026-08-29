"""Records the actual execution environment for reproducibility. All
values here are read from the running interpreter, never hardcoded."""
import platform
import sys


def environment_report() -> dict:
    report = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    try:
        import torch
        report["torch_version"] = torch.__version__
        report["cuda_available"] = torch.cuda.is_available()
    except ImportError:
        report["torch_version"] = "NOT AVAILABLE"
        report["cuda_available"] = False
    try:
        import torchvision
        report["torchvision_version"] = torchvision.__version__
    except ImportError:
        report["torchvision_version"] = "NOT AVAILABLE"
    try:
        import numpy
        report["numpy_version"] = numpy.__version__
    except ImportError:
        report["numpy_version"] = "NOT AVAILABLE"
    try:
        import sklearn
        report["sklearn_version"] = sklearn.__version__
    except ImportError:
        report["sklearn_version"] = "NOT AVAILABLE"
    return report


if __name__ == "__main__":
    import json
    print(json.dumps(environment_report(), indent=2))
