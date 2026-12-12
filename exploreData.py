
import kagglehub
import pandas as pd
import os

path = kagglehub.dataset_download( "anlgrbz/student-demographics-online-education-dataoulad")

print(path)
print(os.listdir(path))

studentInfo = pd.read_csv(os.path.join(path,"studentInfo.csv"))
studentAssessment = pd.read_csv(os.path.join(path,"studentAssessment.csv"))
studentVle = pd.read_csv(os.path.join(path, "studentVle.csv"))
studentRegistration = pd.read_csv(os.path.join(path,"studentRegistration.csv"))
courses = pd.read_csv(os.path.join(path, "courses.csv"))
assessments = pd.read_csv(os.path.join(path, "assessments.csv"))
vle = pd.read_csv(os.path.join(path, "vle.csv"))


# Check if downloaded correctly
print(studentInfo.head())

print("Student Info:",studentInfo.shape)
print("Student Assessment:",studentAssessment.shape)
print("Student VLE:",studentVle.shape)
print("Student Registration:",studentRegistration.shape)
print("Courses:",courses.shape)
print("Assessments:",assessments.shape)
print("VLE:",vle.shape)

# explore
#print(studentInfo.columns)
#print(studentAssessment.columns)
#print(studentVle.columns)
#print(studentRegistration.columns)
#print(courses.columns)
#print(assessments.columns)
#print(vle.columns)

#print(studentInfo.info())
# missin values
#print(studentInfo.isnull().sum())
#print(studentAssessment.isnull().sum())
#print(studentVle.isnull().sum())
#print(studentRegistration.isnull().sum())
#print(courses.isnull().sum())
#print(assessments.isnull().sum())
#print(vle.isnull().sum())

#print(studentInfo["final_result"].value_counts())

#print(studentInfo["code_module"].value_counts())

#print(studentInfo.duplicated().sum())

studentInfo["at_risk"] =studentInfo["final_result"].map({
    "Withdrawn":1,
    "Fail":1,
    "Pass":0,
    "Distinction":0
})

print(studentInfo["at_risk"].value_counts())

courses["cutoff"] = courses["module_presentation_length"]//2
print("\nMidterm cut offs:")
print(courses.to_string(index=False))
courses.to_csv("midterm_cutoffs.csv",index=False)


studentVle = studentVle.merge(
    courses[["code_module","code_presentation","cutoff"]],
    on=["code_module","code_presentation"], how="left")

studentVle_filtered = studentVle[studentVle["date"]<=studentVle["cutoff"]].copy()

print("\nVLE before filtering:",studentVle.shape)
print("VLE after filtering:",studentVle_filtered.shape)

studentAssessment =studentAssessment.merge(assessments,on="id_assessment",how="left")

studentAssessment = studentAssessment.merge(
    courses[["code_module","code_presentation","cutoff"]],
    on=["code_module","code_presentation"], how="left")

studentAssessment_Filtered = studentAssessment[
    (studentAssessment["date_submitted"] <=studentAssessment["cutoff"])&
    (studentAssessment["date"] <=studentAssessment["cutoff"])].copy()

print("\nAssessments before filtering:",studentAssessment.shape)
print("Assessments after filtering:",studentAssessment_Filtered.shape)

studentRegistration = studentRegistration.merge(
    courses[["code_module","code_presentation","cutoff"]],
    on=["code_module","code_presentation"],how="left")

studentReg_Filtered = studentRegistration[
    (studentRegistration["date_registration"]<=
     studentRegistration["cutoff"])&(
        studentRegistration["date_unregistration"].isna() |
        (studentRegistration["date_unregistration"]>
         studentRegistration["cutoff"]))].copy()

print("\nRegistrations before filtering:",studentRegistration.shape)
print("Registrations after filtering:",studentReg_Filtered.shape)

keys = ["code_module","code_presentation","id_student"]

studentInfo_filtered = studentInfo.merge(
    studentReg_Filtered[keys], on=keys, how="inner")

print("\nStudent info before filtering:",studentInfo.shape)
print("Student info after filtering:",studentInfo_filtered.shape)

print("Before filtering:", len(studentInfo))
print("After filtering:", len(studentInfo_filtered))

print("\nUpdated at-risk distribution:")
print(studentInfo_filtered["at_risk"].value_counts())

print("\nUpdated class proportions:")
print(studentInfo_filtered["at_risk"].value_counts(normalize=True))

# Verify cutoff filtering
print("\nFiltering validation:")

print("VLE after cutoff:",(studentVle_filtered["date"]>studentVle_filtered["cutoff"]).sum())

print("Assessments submitted after cutoff:",(studentAssessment_Filtered["date_submitted"]>studentAssessment_Filtered["cutoff"]).sum())

print("Assessments due after cutoff:",(studentAssessment_Filtered["date"] >studentAssessment_Filtered["cutoff"]).sum())

print("Students withdrawn before or at cutoff:",(studentReg_Filtered["date_unregistration"]<=studentReg_Filtered["cutoff"]).sum())