import sys, os
print('PYTHON_EXE', sys.executable)
try:
    import tensorflow as tf
    ver = getattr(tf, '__version__', None)
    if not ver:
        try:
            ver = tf.version.VERSION
        except Exception:
            ver = 'unknown'
    print('TF_VERSION', ver)
except Exception as e:
    print('TF_IMPORT_ERROR', type(e).__name__, e)
print('EYE_EXISTS', os.path.exists(os.path.join('models','eye_model.h5')))
print('YAWN_EXISTS', os.path.exists(os.path.join('models','yawn_model.h5')))
