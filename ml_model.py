"""
CleanCity priority prototype.

The current BBMP CSV has no High/Medium/Low priority labels. Therefore it cannot
supervise a valid priority classifier. This prototype Decision Tree is fitted to
a small, explicitly documented starter policy (not to fabricated BBMP labels).
Treat its output as a provisional triage suggestion until CleanCity obtains
expert-reviewed priority labels from real complaints.
"""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
import pandas as pd

# Starter policy examples are illustrative operational rules, not BBMP records.
TRAINING_EXAMPLES = [
    ("Illegal dumping", "Urban", "large illegal dumping near public area", "High"),
    ("Illegal dumping", "Rural", "waste dumped beside road", "High"),
    ("Overflowing garbage", "Urban", "garbage overflowing and blocking road", "High"),
    ("Overflowing garbage", "Rural", "large garbage pile overflowing", "High"),
    ("Uncollected waste", "Urban", "waste not collected for several days", "Medium"),
    ("Uncollected waste", "Rural", "garbage collection missed for days", "Medium"),
    ("Other", "Urban", "small amount of litter on street", "Low"),
    ("Other", "Rural", "minor litter near public place", "Low"),
    ("Uncollected waste", "Urban", "waste not collected today", "Medium"),
    ("Other", "Urban", "minor scattered waste", "Low"),
    ("Overflowing garbage", "Rural", "overflowing waste creating a public nuisance", "High"),
    ("Illegal dumping", "Urban", "unauthorized dumping", "High"),
]

FEATURES = ["category", "area", "description_signal"]
def signal(description):
    text = (description or "").lower()
    high_words = ["blocking", "overflow", "burning", "hazard", "large pile",
                  "illegal", "dumping", "near school", "near hospital"]
    medium_words = ["days", "uncollected", "not collected", "missed", "smell"]
    if any(word in text for word in high_words):
        return "high_signal"
    if any(word in text for word in medium_words):
        return "medium_signal"
    return "general_signal"

X_train = pd.DataFrame([
    {"category": c, "area": a, "description_signal": signal(d)}
    for c, a, d, label in TRAINING_EXAMPLES
])
y_train = [label for c, a, d, label in TRAINING_EXAMPLES]

_preprocessor = ColumnTransformer([
    ("categorical", OneHotEncoder(handle_unknown="ignore"), FEATURES)
])
_model = Pipeline([
    ("preprocessor", _preprocessor),
    ("tree", DecisionTreeClassifier(max_depth=4, random_state=42,
                                    class_weight="balanced"))
])
_model.fit(X_train, y_train)

def predict_priority(category, area, description):
    sample = pd.DataFrame([{
        "category": category or "Other",
        "area": area or "Urban",
        "description_signal": signal(description)
    }])
    return str(_model.predict(sample)[0])
