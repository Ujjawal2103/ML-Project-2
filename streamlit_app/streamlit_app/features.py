"""Feature engineering - identical to the training pipeline."""
import numpy as np
import pandas as pd

RAW_COLS = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
            "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues",
            "SpecialDay", "Month", "OperatingSystems", "Browser", "Region", "TrafficType",
            "VisitorType", "Weekend"]
MONTHS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITOR_TYPES = ["Returning_Visitor", "New_Visitor", "Other"]


def coerce_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Validate columns and fix dtypes of raw session rows."""
    missing = [c for c in RAW_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    d = df[RAW_COLS].copy()
    w = d["Weekend"]
    if w.dtype == object or str(w.dtype).startswith("str"):
        w = w.astype(str).str.strip().str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0, "yes": 1, "no": 0})
    d["Weekend"] = w.astype(int)
    for c in ["OperatingSystems", "Browser", "Region", "TrafficType"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").astype("Int64").astype(str)
    num = [c for c in RAW_COLS if c not in ["Month", "VisitorType", "OperatingSystems", "Browser", "Region", "TrafficType", "Weekend"]]
    for c in num:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    if d[num].isna().any().any():
        bad = d[num].columns[d[num].isna().any()].tolist()
        raise ValueError(f"Non-numeric / missing values in: {bad}")
    return d


def engineer(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["TotalPages"] = d.Administrative + d.Informational + d.ProductRelated
    d["TotalDuration"] = d.Administrative_Duration + d.Informational_Duration + d.ProductRelated_Duration
    d["AvgTimePerPage"] = d.TotalDuration / d.TotalPages.replace(0, np.nan)
    d["AvgTimePerProductPage"] = d.ProductRelated_Duration / d.ProductRelated.replace(0, np.nan)
    d["ProductPageShare"] = d.ProductRelated / d.TotalPages.replace(0, np.nan)
    d["ProductTimeShare"] = d.ProductRelated_Duration / d.TotalDuration.replace(0, np.nan)
    d["Bounce_Exit_Gap"] = d.ExitRates - d.BounceRates
    d["Bounce_x_Exit"] = d.BounceRates * d.ExitRates
    d["HasPageValue"] = (d.PageValues > 0).astype(int)
    d["LogPageValues"] = np.log1p(d.PageValues)
    d["LogTotalDuration"] = np.log1p(d.TotalDuration)
    d["IsReturning"] = (d.VisitorType == "Returning_Visitor").astype(int)
    d["IsHolidaySeason"] = d.Month.isin(["Nov", "Dec"]).astype(int)
    d["NearSpecialDay"] = (d.SpecialDay > 0).astype(int)
    d["VisitedInfoPages"] = (d.Informational > 0).astype(int)
    d["VisitedAdminPages"] = (d.Administrative > 0).astype(int)
    d["ZeroEngagement"] = (d.TotalDuration == 0).astype(int)
    fill = ["AvgTimePerPage", "AvgTimePerProductPage", "ProductPageShare", "ProductTimeShare"]
    d[fill] = d[fill].fillna(0)
    return d


def prepare(df_raw: pd.DataFrame) -> pd.DataFrame:
    return engineer(coerce_raw(df_raw))
