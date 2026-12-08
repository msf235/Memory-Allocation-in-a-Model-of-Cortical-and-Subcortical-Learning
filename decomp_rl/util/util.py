
from collections import defaultdict


def recursive_to_dict(d):
    if isinstance(d, dict):
        return {k: recursive_to_dict(v) for k, v in d.items()}
    elif isinstance(d, tuple):
        return tuple(recursive_to_dict(x) for x in d)
    else:
        return d


class DefaultDictClean(defaultdict):
    def __str__(self):
        return str(recursive_to_dict(self))

    def __repr__(self):
        return repr(recursive_to_dict(self))

    def __format__(self, format_spec):
        return format(str(self), format_spec)

