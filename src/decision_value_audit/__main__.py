"""python -m decision_value_audit and the decision-value-audit command: run the tool's own command line."""
import pathlib
import runpy
import sys


def run():
    """Run decision_value_audit's command line exactly as `python decision_value_audit.py` would."""
    try:
        runpy.run_path(str(pathlib.Path(__file__).with_name("__init__.py")), run_name="__main__")
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    return 0


if __name__ == "__main__":
    sys.exit(run())
