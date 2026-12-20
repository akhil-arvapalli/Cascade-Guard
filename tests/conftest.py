"""Unit tests run without AI models: every create_app() uses the light config."""

import os

os.environ["CASCADEGUARD_CONFIG"] = "configs/light.yaml"
