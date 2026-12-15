"""Module for model components required for instrument response models."""

from astropy.modeling import Fittable1DModel, Parameter

__all__ = ["MatrixModel"]


class MatrixModel(Fittable1DModel):
    # A response can map photon bins to a different number of detector channels.
    verify_dims_in_fitting = False

    def __init__(self, matrix):
        self.matrix = Parameter(default=matrix, description="The matrix with which to multiply the input.", fixed=True)
        super().__init__()

    def evaluate(self, model_y):
        # Requires input must have a specific dimensionality
        return model_y @ self.matrix
