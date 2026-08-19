# Multiclass Logistic Regression

Implementation and experimental comparison of optimization methods for **multiclass logistic regression**.

The project studies different first-order optimization strategies for solving the multiclass logistic regression problem, with particular focus on **Gradient Descent (GD)** and **Block Coordinate Gradient Descent (BCGD)**. The implemented methods are evaluated using both fixed step sizes and an adaptive **Armijo line search**.

The experiments are performed first on a synthetic dataset and then on the real-world **ISOLET** dataset.

## Project Overview

The goal of this project is to investigate the convergence and computational performance of different optimization algorithms for multiclass logistic regression.

The implementation includes:

* Multiclass softmax likelihood
* Negative log-likelihood objective function
* Analytical gradient computation
* Gradient Descent with:

  * fixed step size
  * Armijo line search
* Randomized Block Coordinate Gradient Descent with:

  * fixed step size
  * Armijo line search
* Gauss-Southwell Block Coordinate Gradient Descent with:

  * fixed step size
  * Armijo line search
* Accuracy evaluation on a held-out test set
* Convergence analysis with respect to:

  * number of iterations
  * CPU time
  * gradient norm
  * negative log-likelihood
  * classification accuracy

## Mathematical Formulation

Given a dataset represented by a matrix

$$ A \in \mathbb{R}^{m \times d}, $$

where `m` is the number of observations and `d` is the number of features, the model learns a matrix

$$
X \in \mathbb{R}^{d \times k},
$$

where `k` is the number of classes.

For an observation $a_i$, the model computes the class scores

$$
z_i = a_i X.
$$

The corresponding class probabilities are obtained using the softmax function:

$$
P(y_i=j|a_i) =
\frac{\exp(z_{ij})}
{\sum_{l=1}^{k}\exp(z_{il})}.
$$

The optimization problem is formulated by minimizing the negative log-likelihood:

$$
f(X) =
-\sum_{i=1}^{m}
\log P(y_i|a_i).
$$

The implementation also uses a numerically stable version of the softmax computation by subtracting the maximum score before applying the exponential function.

## Optimization Methods

### 1. Gradient Descent

The standard Gradient Descent algorithm updates the complete parameter matrix at every iteration.

Two variants are implemented:

**Fixed step size**

The step size is determined using the Lipschitz constant estimate:

$$
\alpha = \frac{1}{L}.
$$

**Armijo line search**

Instead of using a constant step size, the algorithm dynamically searches for a suitable step size satisfying the Armijo sufficient-decrease condition.

The implementation uses:

* `delta = 0.4`
* `gamma = 0.1`

The corresponding implementations are `GM_fixed_stepsize` and `GM_armijo`.

### 2. Randomized Block Coordinate Gradient Descent

Rather than updating the entire matrix, BCGD updates a single randomly selected block (feature) at each iteration.

Two variants are considered:

* Fixed step size
* Armijo line search

The block is selected randomly at every iteration.

### 3. Gauss-Southwell Block Coordinate Gradient Descent

The Gauss-Southwell strategy selects the block associated with the largest gradient norm.

At each iteration:

1. Compute the gradient.
2. Compute the norm of each block.
3. Select the block with the largest norm.
4. Update only that block.

Both fixed-step and Armijo versions are implemented.

## Experimental Setup

### Synthetic Dataset

The first experiment uses a randomly generated dataset.

The synthetic data are constructed using:

* `m = 1000` observations
* `d = 1000` features
* `k = 50` classes

The feature matrix and latent coefficient matrix are generated from Gaussian distributions. The class labels are obtained by selecting the class with the largest generated score.

The dataset is then split into:

* **80% training set**
* **20% test set**

using `random_state=42`.

The implementation also uses PCA to visualize high-dimensional data in two dimensions.

### ISOLET Dataset

The second experiment uses the **ISOLET** dataset retrieved from the UCI Machine Learning Repository using `ucimlrepo`.

The preprocessing pipeline consists of:

1. Loading the ISOLET dataset.
2. Standardizing the features with `StandardScaler`.
3. Encoding the class labels with `LabelEncoder`.
4. Splitting the data into training and test sets.
5. Converting the labels into one-hot encoded vectors.

The dataset contains speech-related features and multiple classes corresponding to spoken letters.

## Evaluation

Each optimization method records several quantities during training:

* Gradient norm
* Negative log-likelihood
* CPU time
* Test accuracy

The project produces several plots to compare the optimization methods.

### Gradient Norm

The gradient norm is plotted against:

* iteration number
* CPU time

This allows convergence rates to be compared independently of the absolute number of iterations.

### Objective Function

The negative log-likelihood is monitored throughout optimization to evaluate how quickly each method minimizes the objective function.

### Classification Accuracy

Test accuracy is evaluated throughout optimization and plotted against CPU time.

This provides a direct comparison between optimization speed and predictive performance.

### Convergence Comparison

The project includes dedicated comparisons between:

* Gradient Descent
* Randomized BCGD
* Gauss-Southwell BCGD

for both:

* fixed step size
* Armijo line search

The convergence curves are compared as a function of both iteration count and CPU time.

## Repository Structure

```text
Multiclass-Logistic-Regression/
│
├── code.py
├── report.pdf
└── README.md
```

- `code.py` - The complete experimental pipeline.
- `report.pdf` - The project report containing the theoretical discussion, experimental analysis, results and conclusions.

## Experimental Goals

The experiments are designed to answer several questions:

1. How does full Gradient Descent compare with Block Coordinate Gradient Descent?
2. Does randomized block selection provide a computational advantage?
3. Does the Gauss-Southwell rule improve convergence?
4. How does an adaptive Armijo step size compare with a fixed step size?
5. Which method reaches a given accuracy or gradient tolerance faster?
6. How do the conclusions change when moving from synthetic data to a real dataset?

## Authors: 
Cecilia Boni, Federica D'Agostino, Marco Munich
