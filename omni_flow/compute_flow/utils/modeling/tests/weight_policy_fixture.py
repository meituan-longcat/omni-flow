"""Independent numerical binding for shared loader policy contract tests."""
from omni_flow.compute_flow.utils.modeling.backend import NumericalModelBackend


class ExplicitNumericalBackend(NumericalModelBackend):
    name = "explicit-numerical"

    def layer(self, operation):
        raise ValueError(f"No layer provider installed for {operation}")

    @staticmethod
    def shared_weights_default():
        return False


MODEL_BACKEND = ExplicitNumericalBackend()
