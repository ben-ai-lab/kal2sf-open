"""Current graph-S reasoning and reference-only evaluation, loaded on demand."""

__all__ = [
    'infer_sf_syntax', 'reference_rows',
    'reason_model_dataset', 'format_model_metrics', 'validate_current_model',
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from importlib import import_module
    return getattr(import_module('.Reasoning_entry', __name__), name)
