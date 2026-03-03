import pandas as pd
import numpy as np


class DefineData:
    """
    A comprehensive data preprocessing and inspection class for customer churn analysis.

    Parameters
    ----------
    train_path : str
        File path to the training CSV dataset.
    test_path : str
        File path to the test CSV dataset.
    target_col : str, optional
        Name of the target column (default: "Churn").
    """

    def __init__(self, train_path: str, test_path: str, target_col: str = "Churn"):
        self.train = pd.read_csv(train_path)
        self.test = pd.read_csv(test_path)
        self.target_col = target_col
        self.datasets = {"train": self.train, "test": self.test}

    # ------------------------------------------------------------------ #
    #  1. Null Percentage Check                                           #
    # ------------------------------------------------------------------ #
    def check_null(self) -> dict[str, pd.DataFrame]:
        """
        Return the null count and null percentage for every column
        in both train and test sets.

        Returns
        -------
        dict[str, pd.DataFrame]
            Keys are "train" and "test".  Each value is a DataFrame with
            columns: [null_count, null_percent].
        """
        results = {}
        for name, df in self.datasets.items():
            null_count = df.isnull().sum()
            null_percent = (df.isnull().sum() / len(df)) * 100
            summary = pd.DataFrame({
                "null_count": null_count,
                "null_percent": null_percent.round(2),
            })
            # Show only columns that have at least one null first
            summary = summary.sort_values("null_percent", ascending=False)
            results[name] = summary
            print(f"\n{'='*60}")
            print(f"  NULL CHECK — {name.upper()} ({df.shape[0]} rows, {df.shape[1]} cols)")
            print(f"{'='*60}")
            print(summary.to_string())
        return results

    # ------------------------------------------------------------------ #
    #  2. Descriptive Statistics (mean, median, mode, info)               #
    # ------------------------------------------------------------------ #
    def check_info(self) -> dict[str, pd.DataFrame]:
        """
        For every column compute mean, median, mode (first mode), std,
        min, max, and unique count.  Non-numeric columns get NaN for
        mean / median / std / min / max but still report mode and unique.

        Returns
        -------
        dict[str, pd.DataFrame]
        """
        results = {}
        for name, df in self.datasets.items():
            records = []
            for col in df.columns:
                mode_val = df[col].mode().iloc[0] if not df[col].mode().empty else np.nan
                entry = {
                    "column": col,
                    "dtype": str(df[col].dtype),
                    "unique": df[col].nunique(),
                    "mode": mode_val,
                }
                if pd.api.types.is_numeric_dtype(df[col]):
                    entry.update({
                        "mean": round(df[col].mean(), 4),
                        "median": df[col].median(),
                        "std": round(df[col].std(), 4),
                        "min": df[col].min(),
                        "max": df[col].max(),
                    })
                else:
                    entry.update({
                        "mean": np.nan,
                        "median": np.nan,
                        "std": np.nan,
                        "min": np.nan,
                        "max": np.nan,
                    })
                records.append(entry)

            info_df = pd.DataFrame(records).set_index("column")
            # Reorder columns for readability
            info_df = info_df[["dtype", "unique", "mean", "median", "mode", "std", "min", "max"]]
            results[name] = info_df

            print(f"\n{'='*60}")
            print(f"  DESCRIPTIVE STATS — {name.upper()}")
            print(f"{'='*60}")
            print(info_df.to_string())
        return results

    # ------------------------------------------------------------------ #
    #  3. Column Type Classification (string / int / float)               #
    # ------------------------------------------------------------------ #
    def check_column_types(self) -> dict[str, dict[str, list[str]]]:
        """
        Classify every column into one of three buckets:
        ``string`` (object / category), ``int``, or ``float``.

        Returns
        -------
        dict[str, dict[str, list[str]]]
            Outer key = dataset name, inner key = type bucket.
        """
        results = {}
        for name, df in self.datasets.items():
            type_map: dict[str, list[str]] = {
                "string": [],
                "int": [],
                "float": [],
            }
            for col in df.columns:
                if pd.api.types.is_integer_dtype(df[col]):
                    type_map["int"].append(col)
                elif pd.api.types.is_float_dtype(df[col]):
                    type_map["float"].append(col)
                else:
                    type_map["string"].append(col)

            results[name] = type_map

            print(f"\n{'='*60}")
            print(f"  COLUMN TYPES — {name.upper()}")
            print(f"{'='*60}")
            for dtype_label, cols in type_map.items():
                print(f"\n  [{dtype_label.upper()}] ({len(cols)} columns)")
                for c in cols:
                    print(f"    • {c}")
        return results


    # ------------------------------------------------------------------ #
    #  5. Target Imbalance Check                                          #
    # ------------------------------------------------------------------ #
    def target_imbalance(self) -> pd.DataFrame:
        """
        Show value counts and percentages for the target column to reveal
        class imbalance.

        Returns
        -------
        pd.DataFrame
            Columns: [count, percent].
        """
        df = self.train

        if self.target_col not in df.columns:
            raise ValueError(
                f"Target column '{self.target_col}' not found in training data."
            )

        counts = df[self.target_col].value_counts()
        percents = (df[self.target_col].value_counts(normalize=True) * 100).round(2)
        summary = pd.DataFrame({"count": counts, "percent": percents})

        ratio = counts.max() / counts.min()

        print(f"\n{'='*60}")
        print(f"  TARGET IMBALANCE — '{self.target_col}'")
        print(f"{'='*60}")
        print(summary.to_string())
        print(f"\n  Imbalance ratio (majority / minority): {ratio:.2f} : 1")
        if ratio > 3:
            print("  ⚠  Significant class imbalance detected! Consider SMOTE / under-sampling.")
        elif ratio > 1.5:
            print("  ⚡ Moderate class imbalance. Monitor model recall/F1 closely.")
        else:
            print("  ✅ Classes are roughly balanced.")
        return summary

    # ------------------------------------------------------------------ #
    #  6. Outlier Detection (IQR method)                                  #
    # ------------------------------------------------------------------ #
    def outlier_detection(self) -> dict[str, pd.DataFrame]:
        """
        Detect outliers in all numeric columns using the IQR method.

        A value is an outlier if it falls below ``Q1 - 1.5*IQR`` or
        above ``Q3 + 1.5*IQR``.

        Returns
        -------
        dict[str, pd.DataFrame]
            Keys are "train" and "test".  Each value is a DataFrame with
            columns: [Q1, Q3, IQR, lower_bound, upper_bound,
                       outlier_count, outlier_percent].
        """
        results = {}
        for name, df in self.datasets.items():
            numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
            records = []
            for col in numeric_cols:
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                outlier_mask = (df[col] < lower) | (df[col] > upper)
                outlier_count = outlier_mask.sum()
                outlier_pct = round(outlier_count / len(df) * 100, 2)
                records.append({
                    "column": col,
                    "Q1": round(q1, 4),
                    "Q3": round(q3, 4),
                    "IQR": round(iqr, 4),
                    "lower_bound": round(lower, 4),
                    "upper_bound": round(upper, 4),
                    "outlier_count": outlier_count,
                    "outlier_percent": outlier_pct,
                })

            outlier_df = pd.DataFrame(records).set_index("column")
            outlier_df = outlier_df.sort_values("outlier_percent", ascending=False)
            results[name] = outlier_df

            print(f"\n{'='*60}")
            print(f"  OUTLIER DETECTION (IQR) — {name.upper()}")
            print(f"{'='*60}")
            print(outlier_df.to_string())

            flagged = outlier_df[outlier_df["outlier_percent"] > 0]
            if not flagged.empty:
                print(f"\n  ⚠  {len(flagged)} column(s) contain outliers.")
            else:
                print("\n  ✅ No outliers detected.")
        return results

    # ------------------------------------------------------------------ #
    #  Convenience: Run All Checks at Once                                #
    # ------------------------------------------------------------------ #
    def run_all(self) -> dict:
        """Execute every check and return a combined results dictionary."""
        return {
            "null_check": self.check_null(),
            "info": self.check_info(),
            "column_types": self.check_column_types(),
            "target_imbalance": self.target_imbalance(),
            "outlier_detection": self.outlier_detection(),
        }
