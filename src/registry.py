from src.dim_reduction import NoReduction, PCAReducer
from src.modeling import LGBMModel, PLSModel, RandomForestModel, XGBModel
from src.preprocessing import (
    ConcatDerivatives,
    MSCPreprocessor,
    SavitzkyGolayPreprocessor,
    SNVPreprocessor,
    WavelengthSelector,
)

PREPROCESSORS = {
    "snv": SNVPreprocessor,
    "msc": MSCPreprocessor,
    "savgol": SavitzkyGolayPreprocessor,
    "concat_derivs": ConcatDerivatives,
    "wavelength_select": WavelengthSelector,
}

REDUCERS = {
    "pca": PCAReducer,
    "none": NoReduction,
}

MODELS = {
    "pls": PLSModel,
    "xgb": XGBModel,
    "lgbm": LGBMModel,
    "rf": RandomForestModel,
}


def get_preprocessor(name: str, params: dict):
    return PREPROCESSORS[name](**params)


def get_reducer(name: str, params: dict):
    return REDUCERS[name](**params)


def get_model(name: str, params: dict):
    return MODELS[name](**params)
