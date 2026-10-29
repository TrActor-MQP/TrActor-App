# Author: Delia Jasper
# Updated: 2026-10-29

# Define relevant data structures

from ast import List
from dataclasses import dataclass
import numpy as np

@dataclass
class Gaussian:
    mean: np.ndarray
    cov: np.ndarray

