"""Portable paths for the SIFRA distribution, independent of the caller's cwd."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PATH_KEYS = ('victim_dir', 'raw_transferset', 'secret_file', 'output')


def resolve_config(value):
    config = dict(value)
    raw_root = str(config.get('root', '.')).replace('${SIFRA_ROOT}', str(PROJECT_ROOT))
    root = Path(os.path.expandvars(raw_root)).expanduser()
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    root = root.resolve()
    config['root'] = str(root)

    def expand(value):
        if isinstance(value, dict):
            return {key: expand(item) for key, item in value.items()}
        if isinstance(value, list):
            return [expand(item) for item in value]
        if isinstance(value, str):
            value = value.replace('${SIFRA_ROOT}', str(root))
            if value.startswith(('models/', 'results/', 'data/', 'private/',
                                 './models/', './results/', './data/', './private/')):
                return str((root / value).resolve())
        return value

    config = expand(config)
    for key in PATH_KEYS:
        if key in config:
            path = Path(os.path.expandvars(config[key])).expanduser()
            config[key] = str((root / path).resolve() if not path.is_absolute()
                              else path.resolve())
    if config.get('secret') == '${SIFRA_SECRET}':
        config['secret'] = os.environ.get('SIFRA_SECRET', '')
        if not config['secret']:
            raise ValueError('Set SIFRA_SECRET to the key matching your local replay models')
    return config
