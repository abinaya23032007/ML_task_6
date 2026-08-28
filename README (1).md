# Online Education Dataset Analysis

## Project Overview

This notebook performs a simple analysis of an online education dataset
using Python. It explores student information, checks final-result
counts, studies the relationship between engagement level and passing,
handles missing values for selected columns, and builds a Logistic
Regression model using `total_clicks` to predict `pass_flag`.

The notebook was created/run in Google Colab with Python 3.

## Dataset

The notebook loads the dataset from:

`/content/online_education_dataset.csv`

The dataset contains **32,593 rows and 14 columns**.

Important columns used in the notebook include:

-   `total_clicks` -- number of clicks/activity recorded for a student.
-   `engagement_level` -- student engagement category: Low, Medium, or
    High.
-   `pass_flag` -- binary target indicating passing status.
-   `final_result` -- final student result.

The dataset also contains demographic, education, performance, risk, and
dropout-related columns.

------------------------------------------------------------------------

## Notebook Cell-by-Cell Explanation

### Cell 1 -- Import NumPy and Pandas

``` python
import numpy as np
import pandas as pd
```

**Explanation:**\
This cell imports the main Python libraries used for numerical and data
analysis.

-   `numpy` (`np`) is used for numerical operations.
-   `pandas` (`pd`) is used for creating and manipulating DataFrames.

**Output:**\
No output is produced.

------------------------------------------------------------------------

### Cell 2 -- Load the Dataset

``` python
import pandas as pd
df=pd.read_csv('/content/online_education_dataset.csv')
```

**Explanation:**\
The `read_csv()` function loads the online education CSV file into a
Pandas DataFrame named `df`.

**Output:**\
No output is produced because the DataFrame is only assigned to the
variable `df`.

------------------------------------------------------------------------

### Cell 3 -- Display Dataset Information

``` python
df.info()
```

**Explanation:**\
`df.info()` gives a summary of the dataset, including:

-   Number of rows
-   Number of columns
-   Column names
-   Non-null values
-   Data types
-   Memory usage

**Output:**

-   32,593 entries
-   14 columns
-   2 floating-point columns
-   4 integer columns
-   8 object/category-type columns
-   Missing values are present in `imd_band`, `total_clicks`,
    `avg_score`, `engagement_level`, and `performance_level`.

For example, `total_clicks` has 29,741 non-null values, meaning it
contains missing values.

------------------------------------------------------------------------

### Cell 4 -- Display the First Five Rows

``` python
df.head()
```

**Explanation:**\
`head()` displays the first five records of the DataFrame. This helps
understand the structure and type of data stored in each column.

**Output:**\
The first five student records are displayed.

The displayed records include columns such as:

-   `id_student`
-   `gender`
-   `region`
-   `highest_education`
-   `studied_credits`
-   `imd_band`
-   `total_clicks`
-   `avg_score`
-   `engagement_level`
-   `performance_level`
-   `risk_level`
-   `pass_flag`
-   `dropout_flag`
-   `final_result`

------------------------------------------------------------------------

### Cell 5 -- Count Each Final Result

``` python
df["final_result"].value_counts()
```

**Explanation:**\
`value_counts()` counts how many students belong to each category of
`final_result`.

**Output:**

  Final Result      Count
  -------------- --------
  Pass             12,361
  Withdrawn        10,156
  Fail              7,052
  Distinction       3,024

**Observation:**\
`Pass` has the highest number of students, followed by `Withdrawn`,
`Fail`, and `Distinction`.

------------------------------------------------------------------------

### Cell 6 -- Calculate Pass Rate by Engagement Level

``` python
df.groupby("engagement_level")["pass_flag"].mean()
```

**Explanation:**\
This cell groups students according to `engagement_level` and calculates
the mean of `pass_flag`.

Because `pass_flag` is binary:

-   `1` represents passing.
-   `0` represents not passing.

Therefore, the mean represents the pass rate for each engagement group.

**Output:**

  Engagement Level     Pass Rate
  ------------------ -----------
  High                  0.781354
  Low                   0.199194
  Medium                0.571530

Approximate percentages:

-   High engagement: **78.14%**
-   Medium engagement: **57.15%**
-   Low engagement: **19.92%**

**Observation:**\
The output shows a higher pass rate for students with higher engagement
levels.

------------------------------------------------------------------------

### Cell 7 -- Visualize Pass Rate by Engagement Level

``` python
import seaborn as sns
import matplotlib.pyplot as plt

sns.barplot(x="engagement_level",y="pass_flag",data=df)
plt.title("Pass Rate by Engagement level")
sns.set_style("whitegrid")
plt.show()
```

**Explanation:**\
This cell creates a bar chart showing the relationship between
engagement level and pass rate.

-   `seaborn` is used to create the bar chart.
-   `matplotlib.pyplot` is used for the title and displaying the plot.
-   The x-axis represents `engagement_level`.
-   The y-axis represents `pass_flag`.

**Output:**\
A bar chart titled **"Pass Rate by Engagement level"** is displayed.

**Interpretation:**\
The chart visually shows that the pass rate is highest for High
engagement students and lowest for Low engagement students.

------------------------------------------------------------------------

### Cell 8 -- Check Missing Values

``` python
df[["total_clicks","pass_flag"]].isnull().sum()
```

**Explanation:**\
This cell checks the number of missing values in the two columns used
for the model:

-   `total_clicks`
-   `pass_flag`

`isnull()` identifies missing values and `sum()` counts them.

**Output:**

  Column           Missing Values
  -------------- ----------------
  total_clicks              2,852
  pass_flag                     0

**Observation:**\
`total_clicks` contains 2,852 missing values, while `pass_flag` has no
missing values.

------------------------------------------------------------------------

### Cell 9 -- Fill Missing Values

``` python
df["total_clicks"]=df["total_clicks"].fillna(0)
df["pass_flag"]=df["pass_flag"].fillna(0)
```

**Explanation:**\
This cell replaces missing values with `0`.

-   Missing `total_clicks` values are replaced with `0`.
-   Missing `pass_flag` values are also replaced with `0`.

Since `pass_flag` already has zero missing values, the second operation
does not change the column.

**Output:**\
No output is produced.

------------------------------------------------------------------------

### Cell 10 -- Prepare Data and Train Logistic Regression

``` python
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

x=df[["total_clicks"]]
y=df[["pass_flag"]]

scaler=StandardScaler()
X_scaled=scaler.fit_transform(x)

model=LogisticRegression(max_iter=1000)
model.fit(X_scaled,y)
```

**Explanation:**\
This cell prepares the data and trains a Logistic Regression model.

#### Step 1 -- Import Scikit-learn classes

-   `StandardScaler` standardizes the feature.
-   `LogisticRegression` creates the classification model.

#### Step 2 -- Select the feature

``` python
x=df[["total_clicks"]]
```

`total_clicks` is used as the input feature.

#### Step 3 -- Select the target

``` python
y=df[["pass_flag"]]
```

`pass_flag` is used as the target.

#### Step 4 -- Standardize the feature

``` python
scaler=StandardScaler()
X_scaled=scaler.fit_transform(x)
```

Standardization transforms the feature so that it is scaled around a
common range based on its mean and standard deviation.

#### Step 5 -- Create the Logistic Regression model

``` python
model=LogisticRegression(max_iter=1000)
```

A Logistic Regression classifier is created with a maximum of 1000
iterations.

#### Step 6 -- Train the model

``` python
model.fit(X_scaled,y)
```

The model learns the relationship between standardized `total_clicks`
and `pass_flag`.

**Output:**\
The fitted model is displayed as:

`LogisticRegression(max_iter=1000)`

The notebook also shows a `DataConversionWarning` because `y` was passed
as a column vector. The warning suggests using a 1-dimensional target,
such as `y.ravel()`. This is a warning rather than a model-training
failure.

------------------------------------------------------------------------

### Cell 11 -- Display Model Coefficient

``` python
print("Model coefficient:",model.coef_[0][0])
```

**Explanation:**\
This cell prints the coefficient learned by the Logistic Regression
model for the `total_clicks` feature.

**Output:**

``` text
Model coefficient: 1.6158442072984183
```

**Interpretation:**\
The coefficient is positive (`1.6158442072984183`). In this model, this
indicates a positive relationship between standardized `total_clicks`
and the likelihood of `pass_flag = 1`.

------------------------------------------------------------------------

### Cell 12 -- Plot Pass Rate in Ordered Engagement Levels

``` python
sns.barplot(
    x="engagement_level",
    y="pass_flag",
    data=df,
    order=["Low","Medium","High"]
)
```

**Explanation:**\
This cell creates another bar chart for pass rate by engagement level.

The important difference is that the categories are explicitly ordered
as:

1.  Low
2.  Medium
3.  High

This makes the progression of engagement levels easier to compare
visually.

**Output:**\
A bar chart is displayed with the engagement levels ordered from **Low →
Medium → High**.

**Interpretation:**\
The chart shows the same pattern found in the numerical analysis: pass
rate increases from Low engagement to Medium engagement and then to High
engagement.

------------------------------------------------------------------------

## Overall Results

The notebook performs the following workflow:

``` text
Load Dataset
     ↓
Inspect Dataset
     ↓
View First Five Rows
     ↓
Count Final Results
     ↓
Calculate Pass Rate by Engagement
     ↓
Visualize Pass Rate
     ↓
Check Missing Values
     ↓
Fill Missing Values
     ↓
Standardize total_clicks
     ↓
Train Logistic Regression
     ↓
Display Model Coefficient
     ↓
Visualize Engagement vs Pass Rate
```

### Key Findings

1.  The dataset contains **32,593 student records** and **14 columns**.
2.  The final results contain four categories: Pass, Withdrawn, Fail,
    and Distinction.
3.  **Pass** is the most common final result with **12,361 students**.
4.  The pass rate is approximately:
    -   **19.92%** for Low engagement
    -   **57.15%** for Medium engagement
    -   **78.14%** for High engagement
5.  `total_clicks` has **2,852 missing values** in the original data.
6.  Missing `total_clicks` values are replaced with `0` before model
    training.
7.  Logistic Regression is trained using only `total_clicks` as the
    input feature.
8.  The model coefficient is **1.6158442072984183**, which is positive.
9.  The plots visually support the observed relationship between
    engagement level and pass rate.

## Technologies Used

-   Python 3
-   NumPy
-   Pandas
-   Seaborn
-   Matplotlib
-   Scikit-learn
-   Google Colab

## Important Note

The notebook focuses on a simple demonstration of data analysis and
Logistic Regression. The model uses only `total_clicks` as its feature
and does not include other available variables such as `avg_score`,
`engagement_level`, `performance_level`, or `risk_level`.

The README describes the cells and outputs that are present in the
provided notebook; it does not add model evaluation metrics that are not
present in the notebook.
