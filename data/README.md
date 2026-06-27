# Data folder

- `example_dataset.csv` is a tiny dataset included only so you can test that the code runs.
- Additional datasets used for evaluation are listed below.
- For the coursework, the agent is evaluated on **unseen datasets** — everything here is for development and testing.
- Do **not** commit large datasets into the repository.

## Datasets Used for Development

Each dataset was selected to exercise a specific aspect of the agent's decision-making:

### example_dataset.csv (Provided)

- **Source:** Provided with the assignment template
- **Rows:** 20
- **Columns:** 6
- **Target:** `label` (binary)
- **Imbalance:** None (ratio = 1.0)
- **Missing data:** None
- **Purpose:** Sanity check — verifies the pipeline runs end-to-end on a trivial dataset.

### titanic.csv

- **Source:** Kaggle Titanic Competition (https://www.kaggle.com/c/titanic)
- **Rows:** 891
- **Columns:** 12
- **Target:** `Survived` (binary: 0 = died, 1 = survived)
- **Imbalance:** Low (ratio = 1.6)
- **Missing data:** `Age` (19.9%), `Cabin` (77.1%), `Embarked` (0.2%)
- **Key challenges:** High-cardinality categoricals (`Name`, `Ticket`, `Cabin`), significant missing data
- **Purpose:** Tests the agent's missing-data handling, high-cardinality detection, and small-dataset strategies (cross-validation).

### winequality-red.csv

- **Source:** UCI Machine Learning Repository (https://archive.ics.uci.edu/dataset/186/wine+quality)
- **Rows:** 1,599
- **Columns:** 12
- **Target:** `quality` (multi-class: 3–8)
- **Imbalance:** Severe (ratio = 68.1)
- **Missing data:** None
- **Delimiter:** Semicolon (`;`)
- **Key challenges:** Severe multi-class imbalance (Quality 3 has only 10 samples, Quality 8 has only 18), all numeric features, non-standard delimiter
- **Purpose:** Tests SMOTE activation, class_weight balancing, re-planning behaviour, and automatic delimiter detection. Demonstrates agent behaviour on intrinsically hard problems where macro F1 is limited by extreme minority classes.

### bank-full.csv

- **Source:** UCI Machine Learning Repository (https://archive.ics.uci.edu/dataset/222/bank+marketing)
- **Rows:** 45,211
- **Columns:** 17
- **Target:** `y` (binary: yes/no — subscribed to term deposit)
- **Imbalance:** High (ratio = 7.5)
- **Missing data:** `poutcome` has `unknown` values (detected as NA after NA-marker normalisation)
- **Delimiter:** Semicolon (`;`)
- **Key challenges:** Large dataset, many categorical features, class imbalance, non-standard NA markers
- **Purpose:** Tests large-dataset adaptations (skip SVC/KNN), class_weight strategy, delimiter detection, and NA-marker normalisation.

### adult.csv

- **Source:** UCI Machine Learning Repository (https://archive.ics.uci.edu/dataset/2/adult)
- **Rows:** 32,561
- **Columns:** 15
- **Target:** `col_14` (binary: `<=50K` / `>50K`) — no header in the file, target is inferred from the last column
- **Imbalance:** Moderate (ratio = 3.2)
- **Missing data:** `?` markers in `workclass`, `occupation`, `native-country` (detected as NA)
- **Key challenges:** **No header row**, `?` as NA marker, mixed numeric/categorical features
- **Purpose:** Tests the agent's header detection logic, NA-marker normalisation, and ability to handle real-world UCI format quirks.

### mushroom.csv

- **Source:** UCI Machine Learning Repository (https://archive.ics.uci.edu/dataset/73/mushroom)
- **Rows:** 8,124
- **Columns:** 23 (all categorical)
- **Target:** `col_0` (binary: `e` = edible / `p` = poisonous) — first column is the class
- **Imbalance:** Very low (ratio = 1.1)
- **Missing data:** `?` markers in `stalk-root` (detected as NA, ~30% missing)
- **Key challenges:** **All-categorical dataset**, no numeric features, no header, target in first position
- **Purpose:** Tests the agent's ability to handle all-categorical datasets, target detection in non-standard positions, and moderate missingness.

### creditcard.csv

- **Source:** Kaggle (https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Rows:** 284,807
- **Columns:** 31
- **Target:** `Class` (binary: 0 = normal, 1 = fraud)
- **Imbalance:** **Extreme** (ratio = 577.9 — only 0.17% fraud)
- **Missing data:** None
- **Key challenges:** Very large dataset, extreme class imbalance, anonymised PCA features (V1–V28)
- **Purpose:** Stress-tests the agent on a combination of large size + extreme imbalance; tests SMOTE's practical limits, re-planning behaviour on difficult problems.

### letter.csv

- **Source:** UCI Machine Learning Repository (https://archive.ics.uci.edu/dataset/59/letter+recognition)
- **Rows:** 20,000
- **Columns:** 17
- **Target:** `col_0` (26-class: A–Z letter recognition)
- **Imbalance:** Very low (ratio = 1.1)
- **Missing data:** None
- **Key challenges:** **26 classes** (highest class count in our test suite), no header, large dataset, all numeric features
- **Purpose:** Tests the agent's ability to handle high multi-class problems (26 classes). Verifies that model selection, evaluation metrics, and confusion matrix scale correctly beyond binary/few-class scenarios.

### ionosphere.csv

- **Source:** UCI Machine Learning Repository (https://archive.ics.uci.edu/dataset/52/ionosphere)
- **Rows:** 351
- **Columns:** 35
- **Target:** `col_34` (binary: `g` = good / `b` = bad radar return)
- **Imbalance:** Low (ratio = 1.8)
- **Missing data:** None
- **Key challenges:** **Small dataset** (351 rows) with **high dimensionality** (34 features), no header, multiple outlier columns
- **Purpose:** Tests the agent's small-dataset strategy (cross-validation, prefer simpler models) combined with relatively high feature count. Verifies outlier detection across many columns.

### drybean.csv

- **Source:** UCI Machine Learning Repository (https://archive.ics.uci.edu/dataset/602/dry+bean)
- **Rows:** 13,611
- **Columns:** 17
- **Target:** `Class` (7-class: dry bean varieties — Seker, Barbunya, Bombay, Cali, Dermason, Horoz, Sira)
- **Imbalance:** Moderate (ratio = 6.8)
- **Missing data:** None
- **Key challenges:** **Highly correlated features** (Area–ConvexArea correlation = 0.9999), moderate class imbalance across 7 classes, multiple outlier columns
- **Purpose:** Tests the agent's correlation detection capability and class_weight strategy on a multi-class problem. The high inter-feature correlation also tests whether the profiler correctly flags potential multicollinearity.

---

## Licensing

- **example_dataset.csv** — Provided by course instructor, for academic use.
- **titanic.csv** — Public domain, Kaggle competition dataset.
- **winequality-red.csv** — CC BY 4.0 (Cortez et al., 2009).
- **bank-full.csv** — CC BY 4.0 (Moro et al., 2014).
- **adult.csv** — CC BY 4.0 (Becker & Kohavi, 1996).
- **mushroom.csv** — CC BY 4.0 (Schlimmer, 1987).
- **creditcard.csv** — ODbL (Dal Pozzolo et al., 2015).
- **letter.csv** — CC BY 4.0 (Frey & Slate, 1991).
- **ionosphere.csv** — CC BY 4.0 (Sigillito et al., 1989).
- **drybean.csv** — CC BY 4.0 (Koklu & Ozkan, 2020).