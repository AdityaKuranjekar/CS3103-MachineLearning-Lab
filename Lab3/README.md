<div align="center">

# 📊 Linear Regression Lab
### CS3103 — Machine Learning Lab | Lab 3

<img src="https://img.shields.io/badge/Course-CS3103-6C63FF?style=for-the-badge&logo=academia&logoColor=white" />
<img src="https://img.shields.io/badge/Language-Python-FFD43B?style=for-the-badge&logo=python&logoColor=blue" />
<img src="https://img.shields.io/badge/Library-scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" />
<img src="https://img.shields.io/badge/Notebook-Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" />

---

**👨‍💻 Student:** Aditya Kailash Kuranjekar  
**🎓 Program:** Integrated Dual Degree — B.Tech in CSE (IIT Patna) + MBA in Digital Business Management (IIM Bodh Gaya)  
**📅 Date:** 11th August 2026

---

</div>

## 📌 Overview

This lab explores **Simple Linear Regression** from first principles — implementing it from scratch using mathematical formulas, then validating against `scikit-learn`. The dataset used is the classic **Auto MPG dataset**, where we predict a car's **fuel efficiency (mpg)** from its **weight**.

---

## 🎯 Problem Statement

> **Given** a dataset of automobile characteristics, **predict the miles-per-gallon (MPG)** fuel efficiency of a car **based on its weight**, using Simple Linear Regression.

The lab walks through:
1. Exploratory Data Analysis of the Auto MPG dataset
2. Manual derivation & implementation of OLS (Ordinary Least Squares) regression
3. Evaluation of the model using standard metrics
4. Validation against `scikit-learn`'s implementation
5. Residual analysis to assess model quality

---

## 📂 Repository Structure

```
Lab3/
├── 📓 AdityaK_2403CS01_lab_3_11August26.ipynb    ← Main Jupyter Notebook (Solutions)
├── 📄 Adityak_2403CS01_Lab-3_11thAugust26.pdf    ← Lab Report (PDF)
├── 📋 Linear_regression_lab___11th_aug__2026.pdf  ← Problem Statement (PDF)
├── 🖼️ fig1_weight_vs_mpg_scatter.png             ← Scatter Plot: Weight vs MPG
├── 🖼️ fig2_fitted_regression_line.png            ← Fitted Regression Line Plot
├── 🖼️ fig3_residual_analysis.png                ← Residual Analysis Plots
└── 📖 README.md                                   ← This file
```

---

## 📚 Dataset — Auto MPG

| Attribute       | Type    | Description                              |
|----------------|---------|------------------------------------------|
| `mpg`           | float   | Miles per gallon (target variable)       |
| `cylinders`     | int     | Number of engine cylinders               |
| `displacement`  | float   | Engine displacement (cubic inches)       |
| `horsepower`    | float   | Engine horsepower                        |
| `weight`        | int     | Vehicle weight (lbs) — **predictor**     |
| `acceleration`  | float   | Time to accelerate 0–60 mph (seconds)   |
| `model-year`    | int     | Model year of the vehicle                |

**Dataset Size:** 398 observations × 7 attributes  
**Missing Values:** 2 (in `horsepower`, handled during preprocessing)  
**Duplicates:** 0

**Descriptive Statistics (Weight & MPG):**

|         | weight      | mpg        |
|---------|-------------|------------|
| count   | 398         | 398        |
| mean    | 2970.42     | 23.51      |
| std     | 846.84      | 7.82       |
| min     | 1613.00     | 9.00       |
| 25%     | 2223.75     | 17.50      |
| 50%     | 2803.50     | 23.00      |
| 75%     | 3608.00     | 29.00      |
| max     | 5140.00     | 46.60      |

---

## 🛠️ Tasks & Solutions

### ✅ Task 1: Dataset Understanding and Exploratory Analysis

**Objective:** Load and explore the Auto MPG dataset — understand its shape, types, and distributions.

**Key Findings:**
- Dataset has **398 rows** and **7 columns**
- `horsepower` has **2 missing values** (handled by mean imputation)
- No duplicate observations
- Selected variables for regression: **weight** (feature) and **mpg** (target)

📊 *Scatter plot (Weight vs MPG) — see `fig1_weight_vs_mpg_scatter.png`*

---

### ✅ Task 2: Data Preprocessing and Train–Test Split

**Objective:** Clean data and split into training and test sets.

**Steps:**
- Dropped rows with missing `horsepower` values
- Selected `weight` as the sole feature (X) and `mpg` as the target (y)
- Applied **80/20 train-test split** (with `random_state=42` for reproducibility)

---

### ✅ Task 3: Understand and Implement the Simple Linear Regression Model

**Objective:** Implement the hypothesis function for SLR.

**Model Equation:**

$$\hat{y} = \theta_0 + \theta_1 \cdot x$$

Where:
- $\hat{y}$ = Predicted MPG
- $x$ = Vehicle weight
- $\theta_0$ = Intercept (bias)
- $\theta_1$ = Slope (weight coefficient)

```python
def predict(X, theta0, theta1):
    return theta0 + theta1 * X
```

---

### ✅ Task 4: Implement the Prediction Error and Loss Function

**Objective:** Compute individual prediction errors and squared loss.

**Formulas:**

$$e_i = y_i - \hat{y}_i \quad \text{(Residual)}$$

$$L_i = e_i^2 = (y_i - \hat{y}_i)^2 \quad \text{(Squared Loss)}$$

---

### ✅ Task 5: Implement the Cost Function

**Objective:** Compute the Mean Squared Error (MSE) over the training set.

**Formula:**

$$J(\theta_0, \theta_1) = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 = \text{MSE}$$

---

### ✅ Task 6: Calculate the Slope and Intercept from Scratch

**Objective:** Derive the optimal OLS parameters analytically.

**Ordinary Least Squares (OLS) Formulas:**

$$\theta_1 = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{n}(x_i - \bar{x})^2}$$

$$\theta_0 = \bar{y} - \theta_1 \cdot \bar{x}$$

**Computed Values:**
- $\theta_1$ (slope) ≈ **−0.00765** (MPG decreases as weight increases)
- $\theta_0$ (intercept) ≈ **46.22**

---

### ✅ Task 7: Generate Predictions Using the Manual Model

**Objective:** Apply the manually computed parameters to generate predictions on the test set.

```python
y_test_pred_manual = theta0 + theta1 * X_test
```

---

### ✅ Task 8: Visualize the Fitted Regression Line

**Objective:** Plot the scatter of data points overlaid with the fitted regression line.

📊 *See `fig2_fitted_regression_line.png`*

The negative slope of the regression line clearly shows the **inverse relationship** between vehicle weight and fuel efficiency — heavier cars consume more fuel.

---

### ✅ Task 9: Implement Evaluation Metrics from Scratch

**Objective:** Compute MSE, RMSE, and R² from scratch on the test set.

| Metric | Formula | Computed Value |
|--------|---------|---------------|
| **MSE** | $\frac{1}{n}\sum(y_i - \hat{y}_i)^2$ | ~16.78 |
| **RMSE** | $\sqrt{\text{MSE}}$ | ~4.10 |
| **R²** | $1 - \frac{\sum(y_i-\hat{y}_i)^2}{\sum(y_i-\bar{y})^2}$ | ~0.69 |

> **Interpretation:** The model explains ~69% of the variance in MPG using only vehicle weight — a strong baseline for a single-feature model.

---

### ✅ Task 10: Implement Simple Linear Regression Using Scikit-learn

**Objective:** Fit the same model using `sklearn.linear_model.LinearRegression`.

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)
y_test_pred_sklearn = model.predict(X_test)
```

---

### ✅ Task 11: Compare Manual and Scikit-learn Implementations

**Objective:** Verify that the manual OLS implementation matches scikit-learn.

| Parameter | Manual Implementation | Scikit-learn |
|-----------|----------------------|--------------|
| Intercept ($\theta_0$) | 46.22 | 46.22 |
| Slope ($\theta_1$) | −0.00765 | −0.00765 |
| MSE | ~16.78 | ~16.78 |
| RMSE | ~4.10 | ~4.10 |
| R² | ~0.69 | ~0.69 |

✅ **Both implementations yield identical results**, confirming correctness of the manual derivation.

---

### ✅ Task 12: Residual Analysis

**Objective:** Analyze the distribution of residuals to assess model assumptions.

**Mean Residual (Test Set):** ≈ **−0.908**

📊 *See `fig3_residual_analysis.png`*

**Commentary:**
1. The mean residual is close to zero, satisfying the **zero-mean condition** for OLS errors
2. A mild **U-shaped (curved) pattern** is visible in the Predicted MPG vs. Residuals plot — not a random scatter
3. This curvature indicates that the **true relationship between weight and MPG is slightly non-linear**
4. The **histogram of residuals** is approximately symmetric and bell-shaped, consistent with normality

---

### ✅ Task 13: Technical Analysis & Synthesis

**Objective:** Reflect on the overall model performance and provide actionable recommendations.

**Summary of Findings:**

| Aspect | Observation |
|--------|------------|
| Feature-Target Relationship | Strong **negative correlation** between weight and MPG |
| Model Fit | R² ≈ 0.69 — good for a single-feature model |
| Residual Pattern | Mild non-linearity detected |
| Assumptions | Near-zero mean residuals; approximately normal distribution |

**Recommendations for Improvement:**
- 🔁 **Polynomial Regression:** Add quadratic term ($weight^2$) to capture the non-linearity
- 📈 **Feature Engineering:** Include additional features (horsepower, displacement) for **Multiple Linear Regression**
- 🔍 **Outlier Detection:** Identify and handle outliers that may be skewing the residuals
- 📐 **Log Transformation:** Apply log(mpg) to linearize the relationship

---

## 🧰 Tech Stack

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.x | Programming language |
| NumPy | Latest | Numerical computing |
| Pandas | Latest | Data manipulation |
| Matplotlib | Latest | Visualization |
| Scikit-learn | Latest | ML library validation |
| Jupyter Notebook | Latest | Interactive development |

---

## 📊 Key Visualizations

<table>
  <tr>
    <td align="center"><b>Fig 1: Weight vs MPG Scatter</b></td>
    <td align="center"><b>Fig 2: Fitted Regression Line</b></td>
    <td align="center"><b>Fig 3: Residual Analysis</b></td>
  </tr>
  <tr>
    <td>Exploratory scatter plot showing the inverse relationship between vehicle weight and fuel efficiency.</td>
    <td>The regression line overlaid on the scatter plot, showing the OLS best-fit line.</td>
    <td>Two panels: Predicted vs. Residuals (showing mild non-linearity) and histogram of residuals.</td>
  </tr>
</table>

---

## 🚀 How to Run

```bash
# Clone the repository
git clone https://github.com/AdityaKuranjekar/CS3103-MachineLearning-Lab.git
cd CS3103-MachineLearning-Lab/Lab3

# Install dependencies
pip install numpy pandas matplotlib scikit-learn jupyter

# Launch Jupyter Notebook
jupyter notebook AdityaK_2403CS01_lab_3_11August26.ipynb
```

---

## 📐 Mathematical Foundation

### Simple Linear Regression Model
$$\hat{y} = \theta_0 + \theta_1 x$$

### OLS Parameter Estimation
$$\theta_1 = \frac{n\sum x_i y_i - \sum x_i \sum y_i}{n\sum x_i^2 - (\sum x_i)^2}$$

$$\theta_0 = \bar{y} - \theta_1\bar{x}$$

### Evaluation Metrics
$$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$

$$\text{RMSE} = \sqrt{\text{MSE}}$$

$$R^2 = 1 - \frac{\text{SS}_{res}}{\text{SS}_{tot}} = 1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}$$

---

## 📝 Conclusion

This lab provided a comprehensive, **bottom-up understanding of Simple Linear Regression**:

- ✅ **Exploratory Analysis** revealed a strong inverse relationship between vehicle weight and MPG
- ✅ **Manual OLS** implementation matched `scikit-learn` exactly, validating mathematical correctness
- ✅ **Evaluation** (R² ≈ 0.69) showed a meaningful fit for a single-predictor model
- ✅ **Residual Analysis** revealed mild non-linearity, suggesting opportunities for model improvement with polynomial features or additional predictors

---

<div align="center">

---

*CS3103 Machine Learning Lab — Lab 3 | IIT Patna × IIM Bodh Gaya*  
*Aditya Kailash Kuranjekar | 11th August 2026*

</div>
