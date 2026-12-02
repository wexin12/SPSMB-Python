"""Fourth candidate version of the FLIP MLP agent."""

import importlib.util
from pathlib import Path

NAME = "Jarvis v4"
directory = Path(__file__).resolve().parent
core_path = directory / "jarvis.py"
spec = importlib.util.spec_from_file_location("jarvis_v4_core", core_path)
if spec is None or spec.loader is None:
    raise ImportError(f"Nepodařilo se načíst Jarvis core: {core_path}")
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)

next_move = core.make_agent(directory / "jarvis_model_v4.pt")
