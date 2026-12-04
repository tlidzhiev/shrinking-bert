import pickle


def patch_datasets_pickler() -> None:
    """
    Make the `datasets` 3.x hasher work on Python >= 3.14.

    Python 3.14 added an `obj` argument to `pickle._Pickler._batch_setitems`, which the
    `datasets` pickler does not pass on. Hashing a dict then fails with
    'TypeError: Pickler._batch_setitems() takes 2 positional arguments but 3 were given',
    e.g. in `load_dataset` for the parquet datasets on the Hub. `datasets` 4 fixes it, but it
    dropped the dataset scripts that CoNLL-2003 needs.
    """
    from datasets.fingerprint import Hasher
    from datasets.utils._dill import Pickler

    if getattr(Pickler, '_lab_patched', False):
        return

    def _batch_setitems(self, items, obj=None):
        if not self._legacy_no_dict_keys_sorting:
            # Ignore the order of the keys, as `datasets` does.
            items = list(items)
            try:
                items = sorted(items)
            except TypeError, ArithmeticError:  # unorderable keys, decimal.InvalidOperation
                items = sorted(items, key=lambda x: Hasher.hash(x[0]))
        pickle._Pickler._batch_setitems(self, iter(items), obj)  # ty:ignore[missing-attribute]

    Pickler._batch_setitems = _batch_setitems
    Pickler._lab_patched = True  # ty:ignore[missing-attribute]
