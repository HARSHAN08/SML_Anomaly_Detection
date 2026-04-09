import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

def load_creditcard(path: str) -> tuple[pd.DataFrame, pd.Series]:
    
    df = pd.read_csv(path)
    print(f"[load] Loaded {len(df):,} rows, {df['Class'].sum():,} anomalies "
          f"({df['Class'].mean()*100:.3f}% anomaly rate)")

    nunique = df.nunique()
    drop_cols = nunique[nunique <= 1].index.tolist()
    if drop_cols:
        print(f"[load] Dropping constant columns: {drop_cols}")
        df.drop(columns=drop_cols, inplace=True)

    X = df.drop(columns=["Class"])
    y = df["Class"]
    return X, y

def load_nslkdd(train_path: str, test_path: str) -> tuple[pd.DataFrame, pd.Series,
                                                           pd.DataFrame, pd.Series]:
    
    cols = [
        "duration","protocol_type","service","flag","src_bytes","dst_bytes","land",
        "wrong_fragment","urgent","hot","num_failed_logins","logged_in",
        "num_compromised","root_shell","su_attempted","num_root","num_file_creations",
        "num_shells","num_access_files","num_outbound_cmds","is_host_login",
        "is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
        "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate",
        "srv_diff_host_rate","dst_host_count","dst_host_srv_count",
        "dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate",
        "dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate",
        "dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"
    ]
    train_df = pd.read_csv(train_path, header=None, names=cols)
    test_df  = pd.read_csv(test_path,  header=None, names=cols)

    train_df["binary_label"] = (train_df["label"] != "normal").astype(int)
    test_df["binary_label"]  = (test_df["label"]  != "normal").astype(int)

    cat_cols = ["protocol_type", "service", "flag"]
    train_df = pd.get_dummies(train_df, columns=cat_cols)
    test_df  = pd.get_dummies(test_df,  columns=cat_cols)

    train_df, test_df = train_df.align(test_df, join="left", axis=1, fill_value=0)

    drop_cols = ["label", "difficulty", "binary_label"]
    X_train = train_df.drop(columns=drop_cols)
    y_train = train_df["binary_label"]
    X_test  = test_df.drop(columns=drop_cols)
    y_test  = test_df["binary_label"]

    print(f"[load] NSL-KDD train: {len(X_train):,} rows, {y_train.sum():,} attacks")
    print(f"[load] NSL-KDD test:  {len(X_test):,} rows,  {y_test.sum():,} attacks")
    return X_train, X_test, y_train, y_test

def load_and_preprocess(
    path: str,
    dataset: str = "creditcard",
    test_size: float = 0.2,
    random_state: int = 42,
    max_train_normal: int = 50_000,
    nsl_test_path: str = None,
) -> tuple:
    
    if dataset == "creditcard":
        X, y = load_creditcard(path)

        split_idx = int(len(X) * (1 - test_size))
        X_train_raw, X_test_raw = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    elif dataset == "nslkdd":
        if nsl_test_path is None:
            raise ValueError("Provide nsl_test_path for NSL-KDD dataset.")
        X_train_raw, X_test_raw, y_train, y_test = load_nslkdd(path, nsl_test_path)

    else:
        raise ValueError(f"Unknown dataset: {dataset}. Use 'creditcard' or 'nslkdd'.")

    feature_names = list(X_train_raw.columns)

    X_train_raw = _impute(X_train_raw)
    X_test_raw  = _impute(X_test_raw)

    var = X_train_raw.var()
    zero_var_cols = var[var == 0].index.tolist()
    if zero_var_cols:
        print(f"[preprocess] Dropping zero-variance columns: {zero_var_cols}")
        X_train_raw = X_train_raw.drop(columns=zero_var_cols)
        X_test_raw  = X_test_raw.drop(columns=zero_var_cols)
        feature_names = list(X_train_raw.columns)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test  = scaler.transform(X_test_raw)

    normal_mask = (y_train.values == 0)
    X_train_normal = X_train[normal_mask]

    if len(X_train_normal) > max_train_normal:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(X_train_normal), max_train_normal, replace=False)
        X_train_normal = X_train_normal[idx]
        print(f"[preprocess] Subsampled normal training set to {max_train_normal:,} rows")

    print(f"[preprocess] Train: {len(X_train):,} | Test: {len(X_test):,} | "
          f"Normal (for OC models): {len(X_train_normal):,} | Features: {len(feature_names)}")

    return X_train, X_test, y_train.values, y_test.values, X_train_normal, scaler, feature_names

def _impute(df: pd.DataFrame) -> pd.DataFrame:
    
    for col in df.columns:
        if df[col].dtype in [np.float64, np.float32, np.int64, np.int32]:
            if df[col].isna().any():
                df[col].fillna(df[col].median(), inplace=True)
        else:
            if df[col].isna().any():
                df[col].fillna(df[col].mode()[0], inplace=True)
    return df
