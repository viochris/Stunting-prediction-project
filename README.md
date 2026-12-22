# 👶 Stuntify, Stunting Status Prediction with Decision Tree, SMOTE-NC & Streamlit

![Python](https://img.shields.io/badge/Python-3.11--3.12-blue?style=flat&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4.2-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Decision Tree](https://img.shields.io/badge/Model-Decision%20Tree-yellowgreen?style=flat)
![SMOTE-NC](https://img.shields.io/badge/Imbalance-SMOTE--NC-4051B5?style=flat)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Status-Educational%20Demo-purple?style=flat)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

## 📌 Overview

This repository contains a machine learning project that classifies the stunting status of children aged 0 to 24 months. It uses four inputs that are easy to collect, namely gender, age, height, and weight, and returns one of four classes, which are `Normal`, `Stunted`, `Severely Stunted`, or `Tall`. The project is meant to show how a model moves from a raw table to something that a person can actually try.

It has two parts that work together. The first is a research notebook (`stunting-prediction.ipynb`) that cleans the data, explores it, compares six classifiers, and tunes the chosen one. The second is a Streamlit app that loads the saved model and returns a prediction from a short form in the browser. The notebook produces the files that the app depends on, so both are kept in the same repository.

**Live app** is available at [stunting-prediction-project.streamlit.app](https://stunting-prediction-project.streamlit.app/)

**Notebook on Kaggle** is available at [stunting-prediction](https://www.kaggle.com/code/viochristian/stunting-prediction)

> **⚠️ Note.** The model is trained on a **synthetic dataset**, not on real patient records. Its near-perfect scores show that it has learned the rule behind the labels, not that it is accurate for real children. This is an educational and portfolio project. It is not a medical device and must not be used for screening or diagnosis.

The data comes from the [Stunting Wasting Dataset (Synthetic)](https://www.kaggle.com/datasets/jabirmuktabir/stunting-wasting-dataset) on Kaggle. It contains 100,000 rows with four features and two labels, `Stunting` and `Wasting`. Only `Stunting` is predicted here, so the `Wasting` column is removed. The raw table has no missing values, but it has 7,308 duplicate rows, which leaves 92,692 rows after they are dropped.

### ✨ Key Features
* 📊 **Exploratory data analysis.** The notebook checks data types, missing values, and duplicates, then draws boxplots and scatter plots for age, height, and weight. It also shows how many rows belong to each class and which features carry the most information. These steps help to explain the later choices, such as why the classes need to be balanced.
* 🥊 **6-model comparison.** Logistic Regression, Random Forest, XGBoost, Gaussian Naive Bayes, K-Nearest Neighbors, and Decision Tree are trained on the same data and checked with stratified 5-fold cross-validation. The list mixes linear, probabilistic, distance-based, and tree-based methods. This makes it possible to see which way of learning suits this dataset, instead of relying on a single model chosen in advance.
* 🔧 **Hyperparameter tuning.** A grid search tries 1,920 Decision Tree configurations, which adds up to 9,600 training runs with five folds. It covers the split rule, the size of the tree, and the strength of pruning. The result shows whether a smaller and simpler tree could perform as well as a fully grown one.
* 🖥️ **Interactive web app.** A short form collects the child's details and returns one of the four classes in a colored box. The form already holds an example, so you can click the button right away to see how a result looks. You can then change any value and submit again to see how the model responds.
* 💾 **Reusable artifacts.** The model, the scaler, and two label encoders are saved with `joblib` and stored in the repository. The app loads these files and does not need to train anything. It also means that the input from the form is transformed in exactly the same way as the training data.

---

## 🎯 Context & Problem Statement

Stunting means that a child is short for their age, usually as a sign of long-term undernutrition. It is commonly defined by the height-for-age (or length-for-age) z-score in the WHO Child Growth Standards, which compares a child with a reference population of the same age and gender. Turning these standards into a small classification project is a practical way to study how a model learns a rule from data.

### 🏥 The Problem
1. **Reading growth tables takes effort.** The cut-off depends on both age and gender, so the same height can be normal for one child and too short for another. A person has to find the right table, the right row, and the right column before reaching an answer. Doing this many times is slow and leaves room for mistakes.
2. **The classes are imbalanced.** About 72% of the rows are `Normal`, while `Severely Stunted` and `Tall` are each below 6%. A model trained on such data can favor the largest class and still look accurate. This matters because the smaller classes are often the ones that deserve the most attention.
3. **A notebook is not a usable tool.** People who do not write code cannot try a model that only lives in a notebook. They would need to install libraries, run every cell in order, and edit code to enter new values. Without an interface, the model stays an experiment that only its developer can use.

### 💡 The Solution
1. 🧼 **Cleaning.** Duplicate rows are removed so that the same record cannot appear in both the training and the test set. The `Wasting` column is also dropped because it is a different nutrition label that this project does not predict. The remaining four features and one target are then converted into numbers.
2. ✂️ **Split first.** An 80/20 stratified split is made before scaling and resampling, so both parts keep the same class proportions. The scaler learns its minimum and maximum from the training part only. This keeps the test set unseen until the evaluation.
3. ⚖️ **Balancing.** SMOTE-NC creates synthetic examples of the smaller classes until every class has 53,644 training rows. It is used instead of plain SMOTE because gender is a categorical feature. The test set is left exactly as it was.
4. 🖥️ **Serving.** A Streamlit form sends the input through the same encoder and scaler that were used in training. The user only has to fill in the fields and click a button. All the technical steps happen behind the page.

## 🧩 Tech Stack Highlights

| Layer | Tool | Role |
| :--- | :--- | :--- |
| **Data source** | Kaggle | Provides the synthetic table of 100,000 rows used for training and testing |
| **Data processing** | Pandas, NumPy | Load the CSV file, inspect it, remove duplicates, and prepare the features. The app also uses Pandas to build the one-row input table |
| **Visualization** | Matplotlib, Seaborn | Draw the outlier plots, class distribution, feature importance, confusion matrices, and the decision tree |
| **Preprocessing** | `LabelEncoder`, `MinMaxScaler` | Turn gender and the target into numbers and bring age, height, and weight into the 0 to 1 range |
| **Imbalanced data** | imbalanced-learn (`SMOTENC`) | Oversamples the minority classes in the training set while keeping gender categorical |
| **Modeling** | scikit-learn, XGBoost | Train, compare, and tune the classifiers with the same splits, so the comparison is fair |
| **Final model** | `DecisionTreeClassifier` | The deployed model. It uses the entropy criterion, reaches a depth of 15, and has 367 leaves |
| **Interface** | Streamlit | Builds the web form, the input checks, and the colored result box using only Python |
| **Serialization** | joblib | Saves the trained objects in the notebook and loads them again in the app |

---

## 🖥️ How the App Works

### 📝 Input Fields

| Field in the app | Meaning | Default | Allowed values |
| :--- | :--- | :---: | :---: |
| Child's Name | Label for the result only | Susy | Required |
| Gender | Male or Female | Male | Two options |
| Age (Months) | Age in months | 19 | 0 to 24 |
| Height (cm) | Body length or height | 91.6 | Above 0, up to 97.6 |
| Weight (kg) | Body weight | 13.3 | Above 0, up to 17.2 |

The training data covers heights from 42.6 to 97.6 cm and weights from 1.0 to 17.2 kg. The form does not allow values above the upper limits, but it does accept values below the lower limits, and those results are not reliable. If the name is empty, or height or weight is 0, the app shows a warning after **🚀 Predict** is clicked and no prediction is made. An age of 0 is valid because it stands for a newborn.

### ⚙️ From Input to Result
1. **Collect.** The form gathers the five fields, where the name is only used to label the result. After the button is clicked, the app first checks that the required values are present. `preprocess.py` then builds a one-row table with the same column names and order as the training data.
2. **Encode and scale.** `model.py` turns gender into a number with the saved encoder and applies the saved `MinMaxScaler` to age, height, and weight. Nothing is fitted again on the new input. This way a value typed in the app is treated exactly like a value seen during training.
3. **Predict.** The Decision Tree follows a path of yes or no questions until it reaches a leaf, then returns `Normal`, `Severely Stunted`, `Stunted`, or `Tall`. The number is converted back into its class name with the target encoder. The whole step takes only a moment because the tree is small.
4. **Display.** The app shows the child's name and the predicted class. `Stunted` appears in a yellow box, `Severely Stunted` in a red box, and `Normal` and `Tall` in a green box. The color makes the result easy to notice, but it is not a medical judgment.

To check the installation, keep the default values and click **🚀 Predict**. The result is **Tall**, which shows that the model, the scaler, and the encoders were all loaded correctly.

The app also prints a "Confidence" value. Because the tree is fully grown, this value is practically always 100% and **should not be read as certainty**. The reason is explained below the screenshot of the web interface.

---

## 📊 Quantitative Metrics

### 🥊 Model Comparison

Cross-validation was run on the SMOTE-NC resampled training set. Test scores use the untouched test set, with macro-averaged recall and precision.

| Model | 5-Fold CV Accuracy | Test Accuracy | Recall | Precision |
| :--- | :---: | :---: | :---: | :---: |
| **Decision Tree** | **100.00%** | **99.99%** | **100%** | **100%** |
| Random Forest | 99.99% | 99.98% | 100% | 100% |
| XGBoost | 99.22% | 98.61% | 98% | 96% |
| K-Nearest Neighbors | 98.43% | 95.71% | 96% | 88% |
| Logistic Regression | 72.85% | Not tested | | |
| Naive Bayes | 43.95% | Not tested | | |

This table shows the models before tuning. Values are rounded, so 100.00% does not mean that every cross-validation prediction was correct. Logistic Regression and Naive Bayes are far behind the others, probably because the class boundaries cannot be described well by their simpler assumptions, so they were not carried over to the test stage.

On the test set, the default Decision Tree made 1 mistake and Random Forest made 3, while XGBoost made 257 and K-Nearest Neighbors made 795. Every mistake was between neighbouring categories, such as `Normal` and `Stunted`.

### 🏁 Final Model (Tuned Decision Tree, Test n=18,539)

| Actual / Predicted | Normal | Severely Stunted | Stunted | Tall |
| :--- | :---: | :---: | :---: | :---: |
| **Normal** | 13,411 | 0 | 0 | 0 |
| **Severely Stunted** | 0 | 1,067 | 0 | 0 |
| **Stunted** | 0 | 0 | 3,008 | 0 |
| **Tall** | 0 | 0 | 0 | 1,053 |

The tuned tree classified every test row correctly. The grid search selected `entropy` with no depth limit and no pruning, and its cross-validation accuracy was about 99.997%.

### ⚠️ Why Is the Score So High?
The dataset is synthetic and its labels appear to follow a clean height-for-age rule. A Decision Tree that is allowed to grow without limits can reproduce such a rule almost exactly, because it keeps splitting until each leaf holds one class. Real measurements contain noise, rounding, and human error, so these scores should not be expected on real data. The result shows that the model copies the labels well, not that it can assess real children.

---

## 🔍 Interpretability Highlights

| Feature | Importance (deployed model) |
| :--- | :---: |
| **Height** | **0.531** |
| Age | 0.390 |
| Gender | 0.079 |
| Weight | 0.000 |

**Height and age carry almost all of the decision.** This matches the idea of stunting, which is judged by height for age. Gender has a small role because the expected height differs slightly between boys and girls.

**Weight has practically no effect on the prediction of the deployed model.** The field is still shown in the form because the model was trained with four features and expects all of them. Changing only the weight is therefore unlikely to change the result.

The notebook also fits a reference Random Forest during exploration, where the importance is 0.558 for height, 0.338 for age, 0.077 for gender, and 0.027 for weight. These numbers differ from the table above because they come from a different model. Importance shows how much a model relies on a feature, not what causes stunting.

---

## 📷 Screenshots

### Decision Tree (Top 3 Levels)
![Decision Tree](assets/decision_tree.png)
*The chart shows the first three levels of the final tree. Each box lists the split rule, the number of samples, and the leading class. Split values are on the 0 to 1 scale produced by `MinMaxScaler`, so the first rule on height, 0.687, is about 80 cm. The full tree is much deeper than what is shown here.*

### Web Application Interface
![App Interface](assets/app_interface.png)
*The form is filled with the default values, and the result appears below it after the Predict button is clicked. The name is repeated above the prediction, and the colored box makes the predicted class easy to see.*

**Why is the confidence 100%?** The confidence is the share of training samples of the predicted class in the leaf that the input reaches. This Decision Tree is fully grown (`max_depth=None`, `min_samples_leaf=1`, `ccp_alpha=0.0`), so its leaves are practically pure and the value is almost always 100%. It is not a measure of certainty. The example shown here is in fact a borderline case, because the model returns `Normal` at 91.5 cm and `Tall` at 91.6 cm for a 19-month-old boy.

---

## 📦 Output Artifacts

The notebook saves the four files below, and the app loads the copies stored in `models/`. They belong together, because the model expects input that was encoded and scaled by these particular objects. If the notebook is run again, the new files should replace the old ones as a set. When the new files are identical to the old ones, Git does not record a change.

| File in `models/` | What it is |
| :--- | :--- |
| `best_model.joblib` | Tuned Decision Tree that makes the prediction |
| `scaler.joblib` | `MinMaxScaler` fitted on the training set for age, height, and weight |
| `Jenis Kelamin_encoder.joblib` | Label encoder that turns gender into a number |
| `Stunting_encoder.joblib` | Label encoder that turns the predicted number back into a class name |

---

## 🏗️ Architecture & Data Flow

### 🔄 End to End Flowchart

```mermaid
flowchart TD
    A["Synthetic dataset (Kaggle)"] --> B["Drop duplicates and Wasting"]
    B --> C["Label encoding and EDA"]
    C --> D["Stratified 80/20 split"]
    D --> E["MinMax scaling (fit on train)"]
    E --> F["SMOTE-NC (train only)"]
    F --> G["6-model comparison"]
    G --> H["Decision Tree tuning"]
    H --> I["Test evaluation"]
    I --> J["Serialization (joblib)"]
    J --> K["Streamlit app"]
```

### 📂 Project Structure

```text
├── app/
│   ├── app.py                        # Streamlit interface
│   ├── model.py                      # Artifact loading and inference
│   └── preprocess.py                 # Input table builder
├── assets/
│   ├── app_interface.png             # App screenshot
│   ├── decision_tree.pdf             # Decision tree (PDF)
│   └── decision_tree.png             # Decision tree (image)
├── models/
│   ├── Jenis Kelamin_encoder.joblib
│   ├── Stunting_encoder.joblib
│   ├── best_model.joblib
│   └── scaler.joblib
├── notebooks/
│   └── stunting-prediction.ipynb     # EDA, training, evaluation
├── .gitignore
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 💻 Installation & Reproduction Steps

### 📋 Prerequisites
* **Python 3.11 or 3.12.** The pinned versions in `requirements.txt` are meant for this range. Some of them do not support older releases, and others may fail to install on newer ones. A virtual environment keeps these libraries separate from your other projects.
* **pip.** It is normally installed together with Python and is used to install every library in `requirements.txt` with a single command. Some of the libraries are only needed by the notebook, but installing them all keeps the setup simple.

### 🅰️ Run It on Kaggle
**[Open the notebook on Kaggle](https://www.kaggle.com/code/viochristian/stunting-prediction)** to read the code, charts, and scores without installing anything.

### 🅱️ Run It Locally

```bash
git clone https://github.com/viochris/Stunting-prediction-project.git
cd Stunting-prediction-project

python -m venv venv
source venv/bin/activate      # on Windows use venv\Scripts\activate

pip install -r requirements.txt
streamlit run app/app.py
```

Run the command from the repository root, because the model paths are relative. If it is started from inside the `app/` folder, the files in `models/` will not be found. Then open `http://localhost:8501`, and press `Ctrl+C` in the terminal when you want to stop the app.

To rerun the notebook locally, install Jupyter with `pip install jupyter`, download the dataset from Kaggle, and change the path `/kaggle/input/stunting-wasting-dataset/stunting_wasting_dataset.csv` to your local file. The grid search tries many combinations, so it can take a while on a computer with few CPU cores.

---

## ✅ Conclusion

This project takes a stunting classification task from a raw table to a working web form. Among the six models that were compared, the Decision Tree was the strongest, and after tuning it classified every row of the test set correctly. It is also small and easy to serve, which makes it a sensible choice for a simple app.

The score should be read together with its context. The data is synthetic and its labels follow a very regular pattern, so the result describes how well the model copies those labels. The main value of the project is the complete and traceable workflow, and the sections below list what works well, what does not, and what could be improved next.

---

## 💪 Strengths
* **Clean test set.** Duplicates are removed first, the data is split next, and the scaler and SMOTE-NC are fitted on the training part only. No information from the test rows reaches these steps. This makes the test result an honest measure of how well the model handles rows it has not seen from the same dataset.
* **Broad comparison.** Six algorithms with different ways of learning are compared before one is chosen. Both cross-validation and a separate test set are used for the strongest four. The choice of the final model can therefore be traced back to printed results in the notebook.
* **Interpretable model.** Every prediction follows a path of simple splits on age, height, gender, or weight. The top levels can be drawn as a chart and explained to someone without a technical background. This is harder to do with a model that combines hundreds of trees.
* **Ready to run.** The trained files are included in the repository and a live app is linked above. After installing the dependencies, one command starts the app without any training step. This is convenient for anyone who wants to try the result first and read the notebook later.

---

## ⚠️ System Limitations

### 🏗️ Architectural Limitations
* **Hardcoded dataset path.** The notebook reads the data from a Kaggle input folder. Running it on another machine requires changing that line to the location of a local copy. This does not affect the app, which only needs the files in `models/`.
* **Pinned library versions.** The saved files were created with scikit-learn 1.4.2 and should be loaded with that version. Loading them with a different release can produce warnings or errors. Upgrading the library means training and saving the model again.
* **No automated tests.** Changes to the code or the libraries have to be checked by hand. A small update could break the form or the loading of the files without being noticed. The problem would only appear when someone opens the app.

### 🔬 Model & Domain Limitations
* **Synthetic data.** Nothing here has been validated on real children. The dataset may not reflect measurement errors, unusual growth patterns, or differences between populations. The predictions must not be used to screen or diagnose anyone.
* **Optimistic cross-validation.** SMOTE-NC is applied before the folds are made, so validation folds contain synthetic rows that resemble rows used for training. The cross-validation scores may look slightly better than they should. The test set is not affected.
* **Errors near some boundaries.** In spot checks, the model mostly matched the WHO -3, -2, and +3 SD cut-offs, but differed in places, by several centimetres at some ages such as 24 months. A child close to a boundary can be placed in the neighbouring class. Results near the limits deserve a manual check against the official tables.
* **Unreliable for unusual inputs.** A height that is very rare for an age, such as a very long newborn, can give inconsistent results. The tree has seen few or no examples of such cases, yet it still returns a class without any warning.
* **Uninformative confidence.** The value is practically always 100%, including for borderline cases. It cannot be used to decide which results need a second look. It should not be shown to anyone as a level of certainty.
* **Limited age range.** Only children from 0 to 24 months are covered. The form does not accept older ages, and the model should not be extended to them without new data.

---

## 🚀 Future Work
* **Compare with a direct WHO z-score calculation.** Stunting is defined by a formula and reference tables, so this calculation is the proper baseline for the task. Running it on the same test rows would show how far the model is from the official cut-offs. It could also replace the model in the app if it proves more reliable.
* **Use a pipeline.** Placing the scaler and SMOTE-NC inside a pipeline would fit them separately within each cross-validation fold. This removes the optimistic effect described above. It also reduces the chance of applying the steps in the wrong order when the code changes.
* **Simplify the inputs and the output.** The weight feature adds almost nothing and the confidence value is not informative. Removing both, or replacing the confidence with the distance to the nearest class boundary, would make the result more honest. This requires training and saving the model again.
* **Add tests.** A few known inputs on each side of the class boundaries could be checked automatically. The tests could also confirm that the saved files load correctly. This would catch problems after a library update before users notice them.
* **Validate on real data.** Measurements collected ethically and with consent would show how the approach behaves outside a synthetic table. The work should involve health professionals who can judge the errors. Until then, the project should remain a learning exercise.

---

## 📄 License
This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---
**Author** [Silvio Christian, Joe](https://www.linkedin.com/in/silvio-christian-joe)

*"Code that speaks Data, Logic that saves lives."*
