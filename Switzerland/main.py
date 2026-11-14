import pandas as pd
from sklearn.tree import DecisionTreeClassifier


def main() -> None:
    df = pd.read_csv("test-input.csv")
    target_col = "slab_released" if "slab_released" in df.columns else df.columns[-1]

    X = df.drop(columns=[target_col])
    y = df[target_col]

    clf = DecisionTreeClassifier(random_state=42)
    clf.fit(X, y)

    feature_names = list(X.columns)
    word = "".join(
        feature_names[feat_idx][0].upper()
        for feat_idx in clf.tree_.feature
        if feat_idx >= 0
    )

    with open("test-output.txt", "w", encoding="utf-8") as f:
        f.write(f"SIGMOID_{word}\n")


if __name__ == "__main__":
    main()