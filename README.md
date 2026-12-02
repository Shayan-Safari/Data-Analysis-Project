# Diabetes Prediction with Machine Learning (PCA + SVM)

Predicting diabetes from health indicators using Principal Component Analysis (PCA) and Support Vector Machines (SVM), and comparing people who do and don't do physical activity.

Built in Python as coursework for the **Machine Learning** module of my BSc (Hons) Computer Science at the University of Hertfordshire (March 2025).

---

## The question

Can a small set of health indicators (such as BMI, general health, physical health and mental health) predict whether someone has diabetes? And does the model behave differently for people who are physically active compared with people who aren't?

## The data

Four CSV files, split into two groups, each with a training set and a test set:

| File | Group | Purpose |
|---|---|---|
| `diabetes_NoActivity_training.csv` | No physical activity | Training |
| `diabetes_NoActivity_test.csv` | No physical activity | Testing |
| `diabetes_PhysActivity_training.csv` | Physically active | Training |
| `diabetes_PhysActivity_test.csv` | Physically active | Testing |

- **Label:** `Diabetes_binary` (0 = no diabetes, 1 = diabetes)
- **Features:** 7 health-indicator columns
- **Size:** around 700 rows per training set and 300 rows per test set

## What I did

1. **Explored the data.** Loaded each dataset with pandas, separated features from labels, and plotted BMI against physical health in a 2×2 grid of scatter plots to look for patterns, overlaps and outliers.
2. **Normalised the features.** Used scikit-learn's `StandardScaler` so every feature has a mean of 0 and a standard deviation of 1, which stops large-valued features like BMI from dominating.
3. **Reduced dimensions with PCA.** Ran PCA on each training set and plotted the data on the first two principal components.
4. **Trained and tuned SVM classifiers.** Split each training set 80/20 into training and validation data, then tested different values of `C` and `gamma` to find the best combination.
5. **Evaluated on unseen test data.** Retrained the best model on the full training set, measured accuracy on the test set and analysed the confusion matrices.
6. **Ran a cross-model check.** Trained on one group and tested on the other, to see how well each model generalises.

## Results

**PCA:** the first two principal components explain about half of the variation in each group.

| Group | PC1 | PC2 | PC1 + PC2 |
|---|---|---|---|
| No Activity | 32.5% | 19.3% | 51.7% |
| Physical Activity | 32.5% | 18.6% | 51.1% |

**SVM tuning (validation accuracy):**

| C, gamma | No Activity | Physical Activity |
|---|---|---|
| 1, 1 | 64.3% | 72.9% |
| 5, 0.5 | 62.1% | 70.7% |
| **0.5, 0.05** | **67.9%** | **80.0%** |

**Final test accuracy** with `C = 0.5, gamma = 0.05`:

| Group | Test accuracy |
|---|---|
| No Activity | 68.7% |
| Physical Activity | 75.0% |

**Cross-model check:**

| Trained on | Tested on | Accuracy |
|---|---|---|
| No Activity | Physical Activity | 73.7% |
| Physical Activity | No Activity | 70.3% |

## What I learned

- **Accuracy isn't the whole story.** The confusion matrices showed where the model went wrong, such as false positives. That matters a lot with health data.
- **Small hyperparameter changes make a big difference.** Lowering `C` and `gamma` gave a simpler, smoother decision boundary that generalised better.
- **The two groups behave differently.** The model performed better on the physically active group, and the data for people with no activity showed more variation and small sub-clusters.
- **Normalise each dataset carefully.** How you scale training and test data affects how fairly you can compare results.

## Tools

Python · pandas · scikit-learn · Matplotlib · Jupyter Notebook

## How to run it

1. Install the requirements:
   ```bash
   pip install pandas scikit-learn matplotlib jupyter
   ```
2. Put the four CSV files in the same folder as the notebook.
3. Open the notebook in Jupyter and run the cells in order.

---

**Author:** Shayan Safarinejad · [LinkedIn](https://www.linkedin.com/in/shayan-safarinejad/) · [GitHub](https://github.com/Shayan-Safari)
