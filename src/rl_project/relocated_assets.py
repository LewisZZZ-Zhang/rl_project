"""Resolve migrated model directories without changing checkpoint bytes."""
from pathlib import Path

def relocated_model_config(config, root):
    result = dict(config)
    marker = '/.runtime/models/'
    for key in ('language_model_name', 'vision_model_name', 'context_vision_model_name', 'native_vision_model_name'):
        value = result.get(key)
        if not isinstance(value, str) or marker not in value or Path(value).exists():
            continue
        relative = Path(value.split(marker, 1)[1])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Invalid model asset path')
        candidate = Path(root)/'.runtime/models'/relative
        if not candidate.is_dir():
            raise FileNotFoundError(candidate)
        result[key] = str(candidate)
    return result
