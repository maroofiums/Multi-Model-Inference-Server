from pathlib import Path

import yaml


class ModelRegistry:

    def __init__(self, config_path: str):
        self.config_path = Path(config_path)
        self.models = {}
        self.load()

    def load(self):
        with self.config_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}

        for model in config.get("models", []):
            self.models[model["name"]] = model

    def get_model(self, name: str):
        return self.models.get(name)

    def list_models(self):
        return [
            model
            for model in self.models.values()
            if model.get("enabled", False)
        ]