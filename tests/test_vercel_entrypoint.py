import importlib
import unittest


class VercelEntrypointTests(unittest.TestCase):
    def test_main_exports_vercel_app(self):
        module = importlib.import_module("main")
        self.assertTrue(callable(getattr(module, "app", None)))


if __name__ == "__main__":
    unittest.main()
