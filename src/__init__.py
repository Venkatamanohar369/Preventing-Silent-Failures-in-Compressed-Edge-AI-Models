"""LabelFree-RegTest: Label-free behavioural regression testing for edge AI models."""

# Import torch and onnxruntime early to avoid Windows C++ DLL initialization conflicts
# when scientific packages (scipy, matplotlib, pyarrow) are imported afterwards.
try:
    import onnxruntime  # noqa: F401
    import torch  # noqa: F401
except ImportError:
    pass

__version__ = "1.0.0"
