"""Run the existing evaluator with the historical task sampling implementation."""
import importlib.util
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
ROBOTWIN = HERE.parents[1]
sys.path.insert(0, str(ROBOTWIN))
sys.path.insert(0, str(ROBOTWIN / 'script'))
name = 'envs.move_pillbottle_pad'
spec = importlib.util.spec_from_file_location(name, HERE / 'historical_task.py')
module = importlib.util.module_from_spec(spec)
sys.modules[name] = module
spec.loader.exec_module(module)
runpy.run_path(str(ROBOTWIN / 'script/eval_policy.py'), run_name='__main__')
