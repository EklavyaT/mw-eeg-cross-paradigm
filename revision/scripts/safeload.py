import pickle, importlib
ALLOWED = {
 ('pandas','DataFrame'),('numpy','dtype'),('builtins','slice'),
 ('numpy._core.multiarray','_reconstruct'),('numpy._core.numeric','_frombuffer'),
 ('numpy.core.multiarray','_reconstruct'),('numpy.core.numeric','_frombuffer'),('numpy','ndarray'),
 ('pandas._libs.arrays','__pyx_unpickle_NDArrayBacked'),('pandas._libs.internals','_unpickle_block'),
 ('pandas.arrays','StringArray'),('pandas.core.arrays.string_','StringArray'),('pandas','StringDtype'),
 ('pandas.core.arrays.string_','StringDtype'),('pandas.core.indexes.base','_new_Index'),
 ('pandas.core.indexes.base','Index'),('pandas.core.indexes.range','RangeIndex'),('pandas','Index'),('pandas','RangeIndex'),
 ('pandas.core.internals.managers','BlockManager'),
}
class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return getattr(importlib.import_module(module), name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")
def load(path):
    with open(path,'rb') as f:
        return SafeUnpickler(f).load()
