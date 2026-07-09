import sys
import importlib
print('PYTHON', sys.version)
try:
    spec = importlib.find_spec('PIL')
    print('PIL_spec', spec)
except Exception as e:
    print('PIL_find_spec_error', e)
print('sys.path sample:', sys.path[:5])
try:
    from PIL import Image
    print('Image module path', getattr(Image, '__file__', 'built-in'))
    print('Image imported OK')
except Exception as e:
    print('IMPORT_ERROR', type(e).__name__, e)
