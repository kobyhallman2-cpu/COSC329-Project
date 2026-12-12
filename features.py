from exploreData import (
    studentInfo_filtered,
    studentVle_filtered,
    studentAssessment_Filtered,
    studentReg_Filtered,
    vle)

keys = ["code_module","code_presentation","id_student"]

vleFeatures = studentVle_filtered.groupby(keys).agg(
    total_clicks=("sum_click","sum"),
    active_days=("date","nunique")).reset_index()

vleFeatures["avg_daily_clicks"] = (
    vleFeatures["total_clicks"]/vleFeatures["active_days"])

assessmentFeatures = studentAssessment_Filtered.groupby(keys).agg(
    avg_score=("score","mean"),
    num_assessments=("id_assessment","nunique"),
    min_score=("score","min"),
    max_score=("score","max")).reset_index()


forumData = studentVle_filtered.merge(
    vle[["code_module", "code_presentation", "id_site", "activity_type"]],
    on=["code_module", "code_presentation", "id_site"],
    how="left")

forumData = forumData[
    forumData["activity_type"] == "forumng"]

forumFeatures = forumData.groupby(keys).agg(
    total_forum_clicks=("sum_click", "sum"),
    active_forum_days=("date", "nunique")).reset_index()


registrationFeatures = studentReg_Filtered[
    keys +["date_registration"]].copy()


data = studentInfo_filtered.merge(vleFeatures, on=keys,how="left")

data =data.merge(assessmentFeatures,on=keys, how="left")

data = data.merge(registrationFeatures, on=keys,how="left")

data = data.merge(forumFeatures, on=keys, how="left")


print("\nCombined dataset:")
# print(data.head())

print(data[[
    "total_clicks",
    "active_days",
    "avg_daily_clicks",
    "avg_score",
    "num_assessments",
    "min_score",
    "max_score",
    "date_registration",
    "total_forum_clicks",
    "active_forum_days"
]].head().to_string(index=False))

print("\nDataset shape:")
print(data.shape)


data.to_csv("student_features.csv",index=False)

#print("\nFeature engineering completed successfully.")