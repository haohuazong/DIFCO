"""Data and pretrained models for installed and editable checkouts."""
from pathlib import Path
from difco import data, models

DATA_ROOT = Path(data.__file__).resolve().parent
MODELS_ROOT = Path(models.__file__).resolve().parent
V80_REFERENCE_TURBINE_PATH = DATA_ROOT / "reference_turbines" / "vestas_v80.yaml"
CABLE_NEURAL_NETWORK_ROOT = MODELS_ROOT / "cable_length"
