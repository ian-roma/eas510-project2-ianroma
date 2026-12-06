""" src/evaluate.py -- vote profiles and figures from the final tree

Sources: Geron (2022) chapter 3 (confusion matrices) and chapter 6 (leaf probabilities, drawing a tree);
scikit-learn example "understanding the decision tree structure" (walking tree_ to read each leaf's rule).
"""

import matplotlib
matplotlib.use("Agg") # save figures to file
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.tree import plot_tree

from config import BAND, CATEGORICAL, NUMERIC

def names(pipe):
    """Column names after preprocessing, e.g. 'num__age' -> 'age', 'cat__race_group_White' -> 'race_group_White'."""
    return [n.split("__")[1] for n in pipe[0].get_feature_names_out()]


def leaf_rules(pipe):
    """The yes/no questions that lead to each leaf, e.g. 'voted_primary <= 0.5 AND age > 40.5'."""
    tree, cols, rules = pipe[-1].tree_, names(pipe), {}

    def walk(node, path):
        if tree.children_left[node] == -1:  # no children = a leaf: save its path
            rules[node] = " AND ".join(path)
        else:  # otherwise follow both branches
            question, cut = cols[tree.feature[node]], tree.threshold[node]
            walk(tree.children_left[node], path + [f"{question} <= {cut:.1f}"])
            walk(tree.children_right[node], path + [f"{question} > {cut:.1f}"])

    walk(0, [])  # start at the top of the tree
    return rules


def leaf_profiles(pipe, train, test):
    """One row per leaf: its rule, its size, and its turnout in training, 2022 and 2024."""
    def by_leaf(data):  # group people by the leaf they land in
        return data.groupby(pipe[-1].apply(pipe[0].transform(data[NUMERIC + CATEGORICAL])))["voted"]

    y22, y24 = test[test["year"] == 2022], test[test["year"] == 2024]
    table = pd.DataFrame({"people_train": by_leaf(train).size(), "turnout_train": by_leaf(train).mean(),
                          "turnout_2022": by_leaf(y22).mean(), "turnout_2024": by_leaf(y24).mean()})
    for period in ["train", "2022", "2024"]:  # True if that period's turnout is between 0.3 and 0.7
        table[f"middle_{period}"] = table[f"turnout_{period}"].between(*BAND)
    table["rule"] = pd.Series(leaf_rules(pipe))
    return table.sort_values("turnout_train").round(3)


def save_figures(results, pipe, X_test, y_test, out):
    """Three figures for the report: accuracy by model, confusion matrix, top of the tree."""
    acc = results.pivot(index="model", columns="data", values="accuracy").loc[results["model"].unique()]
    acc.plot.bar(figsize=(10, 4.5), rot=20, ylim=(0, 1), ylabel="Accuracy (higher is better)", title="Accuracy by model")
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3)  # legend below the bars
    plt.savefig(out / "accuracy_by_model.png", dpi=150, bbox_inches="tight")
    plt.close()

    ConfusionMatrixDisplay.from_estimator(pipe, X_test, y_test, display_labels=["Did not vote", "Voted"])
    plt.savefig(out / "confusion_tuned_tree.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(22, 9))
    plot_tree(pipe[-1], max_depth=3, feature_names=names(pipe), filled=True, proportion=True, fontsize=8)
    plt.savefig(out / "tree_top3.png", dpi=110, bbox_inches="tight")
    plt.close()