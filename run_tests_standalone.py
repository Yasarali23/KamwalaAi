"""
run_tests_standalone.py

A minimal test runner used ONLY because this sandbox has no network
access and cannot pip-install pytest. It discovers Test* classes and
test_* methods in tests/test_smc_and_backtest.py and runs them with
plain assert semantics, reporting pass/fail per test.

On your own machine (with internet), just run:
    python3 -m pytest tests/ -v
which is the intended, full-featured way to run this suite.
"""
import os
import sys
import traceback
import importlib

# Ensure the parent of this package (xauusd_engine/..) is on sys.path so
# `import xauusd_engine...` resolves regardless of the current working
# directory or how this script was invoked.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_THIS_DIR)
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

MODULE_PATH = "xauusd_engine.tests.test_smc_and_backtest"


def main():
    mod = importlib.import_module(MODULE_PATH)
    test_classes = [obj for name, obj in vars(mod).items()
                     if isinstance(obj, type) and name.startswith("Test")]

    total = 0
    passed = 0
    failures = []

    for cls in test_classes:
        instance = cls()
        method_names = [m for m in dir(instance) if m.startswith("test_")]
        for m in method_names:
            total += 1
            try:
                getattr(instance, m)()
                passed += 1
                print(f"PASS  {cls.__name__}.{m}")
            except Exception as e:
                failures.append((cls.__name__, m, e, traceback.format_exc()))
                print(f"FAIL  {cls.__name__}.{m}  -> {e}")

    print()
    print(f"{passed}/{total} passed")
    if failures:
        print()
        print("=" * 70)
        print("FAILURE DETAILS")
        print("=" * 70)
        for cls_name, m, e, tb in failures:
            print(f"\n{cls_name}.{m}:")
            print(tb)
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
