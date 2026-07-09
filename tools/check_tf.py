import sys
print('PYTHON', sys.version)
try:
    import tensorflow as tf
    print('TF_OK', tf.__version__)
except Exception as e:
    print('TF_ERR', type(e).__name__, str(e))
