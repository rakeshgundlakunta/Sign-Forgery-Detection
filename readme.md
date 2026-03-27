# Pairwise Distance and Kernel Utilities

This project provides Python utilities to compute **pairwise distances, similarity measures, and kernel functions** that are widely used in **machine learning, data analysis, and scientific computing**.

The module supports multiple distance metrics and kernel functions that help measure similarity between datasets, which is essential for algorithms like **K-Nearest Neighbors, Clustering, Support Vector Machines, and Recommendation Systems**.

---

## Features

- Compute **pairwise distances** between datasets
- Supports multiple distance metrics:
  - Euclidean Distance
  - Manhattan Distance
  - Cosine Distance
  - Haversine Distance
- Compute **paired distances**
- Includes kernel functions used in machine learning:
  - Linear Kernel
  - Polynomial Kernel
  - Sigmoid Kernel
  - RBF (Radial Basis Function) Kernel
  - Laplacian Kernel
- Works with **NumPy arrays and sparse matrices**
- Supports **parallel computation using Joblib**

---

## Technologies Used

- Python
- NumPy
- SciPy
- Joblib
- Scikit-learn utilities

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/pairwise-distance-utils.git
cd pairwise-distance-utils
```

Install required dependencies:

```bash
pip install numpy scipy joblib scikit-learn
```

---

## Project Structure

```
project/
│
├── pairwise.py        # Main implementation file
├── README.md          # Project documentation
└── requirements.txt   # Project dependencies
```

---

## Example Usage

### Euclidean Distance

```python
import numpy as np
from pairwise import euclidean_distances

X = np.array([[1, 2], [3, 4]])
Y = np.array([[5, 6]])

dist = euclidean_distances(X, Y)
print(dist)
```

---

### Cosine Similarity

```python
import numpy as np
from pairwise import cosine_similarity

X = np.array([[1, 0], [0, 1]])

similarity = cosine_similarity(X)
print(similarity)
```

---

## Supported Distance Functions

| Function | Description |
|--------|-------------|
| `euclidean_distances()` | Computes Euclidean distance between samples |
| `manhattan_distances()` | Computes Manhattan (L1) distance |
| `cosine_distances()` | Computes cosine distance |
| `haversine_distances()` | Computes geographic distance between latitude and longitude coordinates |

---

## Kernel Functions

| Kernel | Description |
|------|-------------|
| Linear Kernel | Computes linear similarity between vectors |
| Polynomial Kernel | Used for non-linear classification problems |
| Sigmoid Kernel | Works similar to neural network activation |
| RBF Kernel | Gaussian kernel commonly used in SVM |
| Laplacian Kernel | Alternative kernel for similarity computation |

---

## Applications

This project can be used in:

- Machine Learning algorithms
- Clustering techniques (K-Means, Hierarchical)
- Recommendation systems
- Natural Language Processing
- Image similarity detection
- Data analysis and scientific computing

---

## License

This project follows the **BSD 3-Clause License**.

---

## Author

Developed for educational and machine learning experimentation purposes.