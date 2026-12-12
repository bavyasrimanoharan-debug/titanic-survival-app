"""Train the Titanic survival model and save it for the Streamlit app."""
import joblib
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["pclass", "sex", "age", "fare"]


def train_model():
    df = sns.load_dataset("titanic")[["survived"] + FEATURES].dropna()
    df["sex"] = (df["sex"] == "female").astype(int)   # 1 = female, 0 = male
    X, y = df[FEATURES], df["survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    model = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_train, y_train)
    return model, model.score(X_test, y_test)


if __name__ == "__main__":
    model, acc = train_model()
    print("Test accuracy:", round(acc, 3))
    joblib.dump(model, "model.joblib")
    print("Saved model.joblib")
