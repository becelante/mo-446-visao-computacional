"""S do predicoes_teste.csv com a métrica oficial da competição, mais as métricas de detecção e localização."""
import json

from pipeline import config
from pipeline.step_5_test import score_csv

if __name__ == "__main__":
    print(json.dumps(score_csv(config.PREDICTIONS), indent=2))
