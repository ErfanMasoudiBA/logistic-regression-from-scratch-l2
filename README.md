# Logistic Regression from Scratch with L2 Regularization

This project implements **Logistic Regression from scratch** using Python and NumPy.  
The main goal is to understand how logistic regression works internally, including cost computation, gradient descent optimization, model evaluation, and the effect of **L2 Regularization**.

## Project Overview

In this project, a binary classification model was built without using high-level machine learning models for the main implementation. The model was trained using gradient descent and evaluated using several classification metrics.

The project includes:

- Logistic Regression implementation from scratch
- Binary cross-entropy loss
- Gradient descent optimization
- Model evaluation using:
  - Accuracy
  - Precision
  - Recall
  - F1-score
- L2 Regularization
- Hyperparameter tuning for different lambda values
- Analysis of underfitting and regularization effects
- Visualization of model performance

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Model

The model uses the sigmoid function:

````python
sigmoid(z) = 1 / (1 + exp(-z))
````
The prediction is computed as:

````python
y_pred = sigmoid(X @ w + b)
````
The loss function is binary cross-entropy:

````python
loss = -1/m * sum(y * log(y_pred) + (1 - y) * log(1 - y_pred))
````
With L2 Regularization, the cost becomes:

````python
cost = binary_cross_entropy + (lambda / (2m)) * sum(w^2)
````
## L2 Regularization

L2 Regularization was added to reduce the size of model weights and prevent overfitting.

Different values of `lambda` were tested:

python
lambda_values = [0, 0.001, 0.01, 0.1, 1, 10, 100, 1000]

## Results

The model performed very well without regularization. However, L2 Regularization helped reduce the weight norm.

Summary of important results:

| Lambda | Test Accuracy | Test Recall | Weight Norm |
|---:|---:|---:|---:|
| 0 | 0.9890 | 0.9861 | 2.5903 |
| 0.1 | 0.9890 | 0.9861 | 2.5775 |
| 1 | 0.9890 | 0.9861 | 2.4682 |
| 10 | 0.9846 | 0.9861 | 1.7932 |
| 100 | 0.9560 | 1.0000 | 0.8327 |
| 1000 | 0.8879 | 1.0000 | 0.2968 |

## Visual Results

### Training Loss Without Regularization

The baseline model converged smoothly during training.

![Training Loss Without Regularization](images/training_loss_without_regularization.png)

### Training Loss With L2 Regularization

The regularized model also converged successfully, while applying an additional penalty to large weights.

![Training Loss With L2 Regularization](images/training_loss_with_l2_regularization.png)

### Effect of Lambda on Model Performance

Different values of `lambda` were tested to analyze the trade-off between model performance and regularization strength.

![Lambda vs Model Performance](images/lambda_vs_metrics.png)

### Effect of Lambda on Weight Norm

As `lambda` increased, the weight norm decreased, showing the expected effect of L2 Regularization.

![Lambda vs Weight Norm](images/lambda_vs_weight_norm.png)


## Key Observations

- Small values of `lambda`, such as `0.1`, had almost no effect on the model.
- Increasing `lambda` reduced the weight norm.
- `lambda=1` preserved model performance while slightly reducing weights.
- `lambda=10` provided stronger regularization with only a small performance drop.
- Very large values such as `lambda=1000` caused underfitting.
- Recall alone is not enough for evaluating the model; precision and F1-score should also be considered.

## Best Lambda

Based on the results:

text
Best lambda for preserving performance: lambda = 1
Best lambda for stronger regularization: lambda = 10

The final recommended value is:

text
lambda = 1

because it keeps the test performance almost unchanged while reducing the weight norm.

## Final Conclusion

This project demonstrates how Logistic Regression works internally and how L2 Regularization affects model complexity.
The experiments show that regularization can reduce model weights, but choosing a very large lambda may lead to underfitting.

Overall, the from-scratch implementation achieved strong performance and provided a clear understanding of the training process and the impact of regularization.

## Repository Structure

```text
.
├── notebooks
├── README.md
├── requirements.txt
└── images/
├── accuracy_plot.png
├── metrics_plot.png
└── weight_norm_plot.png
```
## How to Run

1. Clone the repository:

```bash
git clone https://github.com/ErfanMasoudiBA/logistic-regression-from-scratch-l2.git
```
2. Go to the project directory:

```bash
cd logistic-regression-from-scratch-l2
```
3. Install dependencies:

```bash
pip install -r requirements.txt
```
4. Run the notebook:

```bash
jupyter notebook
```
## Requirements

Example `requirements.txt`:

```text
numpy
pandas
matplotlib
scikit-learn
jupyter
```
## Author

Created as a machine learning practice project for understanding Logistic Regression and L2 Regularization from scratch.


---

## `requirements.txt`

```txt
numpy
pandas
matplotlib
scikit-learn
jupyter
````
