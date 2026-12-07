"""Entrypoint for the original two-model-source frozen confirmation study."""
from fixed_assessment import evaluate, setup

if __name__=="__main__":
    setup()
    evaluate()
