# feature_service.py - streaming feature engineering helpers
import pandas as pd, numpy as np
def transform_single(tx):
    # returns dict of transformed features expected by model_server
    # keep minimal to match training pipeline
    return tx
