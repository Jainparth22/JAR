"""Load the employee table and describe its columns."""
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "data.csv"

# The first 1,470 rows have the size and attrition rate of the public IBM HR
# Analytics table (fictional employees). Where the other 500 rows came from is
# not recorded, so the main experiments leave them out. See experiment E5.
BASE_ROWS = 1470

TARGET = "Attrition"
USELESS = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]  # constant or an id
PROTECTED = ["Age", "Gender", "MaritalStatus"]

# Our own proxy mapping of columns to Job Embeddedness Theory. It is an
# interpretation for experiment E4, not a validated embeddedness questionnaire.
JET_GROUPS = {
    "Links": ["YearsAtCompany", "YearsInCurrentRole", "YearsWithCurrManager", "TotalWorkingYears",
              "NumCompaniesWorked", "RelationshipSatisfaction"],
    "Fit": ["JobSatisfaction", "EnvironmentSatisfaction", "JobInvolvement", "WorkLifeBalance",
            "JobRole", "Department", "EducationField", "Education", "DistanceFromHome"],
    "Sacrifice": ["MonthlyIncome", "StockOptionLevel", "JobLevel", "PercentSalaryHike",
                  "YearsSinceLastPromotion", "TrainingTimesLastYear"],
}


def load(path=DATA_PATH):
    """Return (features, target, extra_features, extra_target). Target 1 means the person left."""
    table = pd.read_csv(path)
    y = (table[TARGET].str.strip() == "Yes").astype(int)
    if table[TARGET].str.strip().isin(["Yes", "No"]).mean() != 1:
        raise ValueError("Attrition must be Yes or No in every row.")
    x = table.drop(columns=[TARGET, *USELESS])
    return x.iloc[:BASE_ROWS], y.iloc[:BASE_ROWS], x.iloc[BASE_ROWS:], y.iloc[BASE_ROWS:]


def categorical_columns(x):
    return [c for c in x.columns if not pd.api.types.is_numeric_dtype(x[c])]
