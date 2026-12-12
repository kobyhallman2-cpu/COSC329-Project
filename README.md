Predicting at-risk students using Open University Learning Analytics Dataset (OULAD). 

required packages: 
pandas
numpy
kagglehub
scikit-learn
imbalanced-learn
xgboost
matplotlib

exploreData.py 
- downloads the OULAD dataset, contains 7 csv files: studentInfo, studentAssessment, studentVle, studentRegistration, courses, assessments, and vle.
- explore the dataset
- created a target variable. since the original dataset has 4 possible results, i converted these into binary classification. Class 0: Not at-Risk (Pass or Distinction) Class 1: at-Risk (Fail or withdrawn) so the ML will predict 0 or 1 
- calculate the mid term cut off by dividing each course length in half and saves results to CSV file ( midterm_cutoffs.csv)
- filter the data to prevent data leakage, filters VLE interactions, assessment data,student registeration and student information. removes any data after the mid term cut off.

features.py
- feature engineering
- imports the filtered datasets from the exploreData.py
- creates the VLE, assessment, forum engagment features and extract registration features. 
- combines all features into a dataset, saves to a final dataset (student_features.csv)

preprocess.py
- prepare data for ML
- loads the student features dataset
- haneles missing numerical and categorical values
- removes id_student and final_result (prevents data leakage)
- sepeartes features and target variables
- identifys catergorical and numerical features
- splits data into 80% training and 20% testing
- creates a preprocessor- scales numerical values, encode: categorical variables into binary columns
- apply SMOTE to balance classes

crossvalidation.py
- imports the training data
- defines the classification models: random forest, XGBoost, Logistic Regression, SVM,and Navie bayes.
- difines the evaluation metrics: precision, recall, f1, and ROC AUC
- preform 10 fold cross validation on 25 trials, loop through each classification model 
- create a ML pipline to ensure SMOTE is applied to training data
- store the averge preformanace across 10 folds for each metric
- saves the CV results (cross_validation_results.csv)
- calculates the mean and standard deviation and saves to cross_validation_summary.csv
evaluation.py
- imports the processed data
- trains each model
- make predictions 
- create prediction scores for ROC-AUC
- calculate the evaluation metrics : precision, recall, f1, and ROC AUC

plot_results.py
- load the cross validation summary
- separate the means and SD to create a bar plot
- saves the plot to model_comparison.png

HOW TO RUN:
since the project performs 10 fold CV across 25 trials for 5 classification models, the CV process takes about 40 mintues to execute.
run these in order:
python3 features.py
python3 crossvalidation.py
python3 evaluation.py
python3 results.py

Output files: 
midterm_cutoffs.csv
student_features.csv
cross_validation_results.csv
cross_validation_summary.csv
model_comparison.png 




references:

https://www.geeksforgeeks.org/machine-learning/random-forest-regression-in-python/

https://www.geeksforgeeks.org/machine-learning/smote-for-imbalanced-classification-with-python/

https://www.geeksforgeeks.org/machine-learning/xgbclassifier/

https://xgboost.readthedocs.io/en/stable/get_started.html

https://www.geeksforgeeks.org/machine-learning/understanding-logistic-regression/

https://www.geeksforgeeks.org/machine-learning/support-vector-machine-algorithm/

https://www.datacamp.com/tutorial/naive-bayes-scikit-learn

https://www.geeksforgeeks.org/machine-learning/cross-validation-machine-learning/
