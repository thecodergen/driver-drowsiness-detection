import os
import shutil
import stat

path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '.venv'))
if not os.path.exists(path):
    print('NO_EXIST', path)
else:
    def onerror(func, path, exc_info):
        try:
            os.chmod(path, stat.S_IWRITE)
            func(path)
        except Exception as e:
            print('REMOVE_ERROR', path, type(e).__name__, e)
    shutil.rmtree(path, onerror=onerror)
    print('REMOVED', path, os.path.exists(path))
