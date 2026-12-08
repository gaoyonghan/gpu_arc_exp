from .loaders import LOADERS
from .postprocessors import POSTPROCESSORS
from .predictors import PREDICTORS
from .preprocessors import PREPROCESSORS

COMPONENTS = {
    **LOADERS,
    **PREPROCESSORS,
    **PREDICTORS,
    **POSTPROCESSORS,
}


def build_components(record):
    return {
        role: COMPONENTS[name]()
        for role, name in record["components"].items()
    }
