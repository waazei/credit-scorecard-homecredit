# -*- coding: utf-8 -*-
"""
Scorecard tín dụng trên bộ dữ liệu Home Credit Default Risk (Kaggle)
====================================================================
Quy trình
  1. Nạp và làm sạch application_train, tạo biến tỷ lệ
  2. Tổng hợp biến lịch sử tín dụng từ bureau.csv và previous_application.csv
  3. Chia train/test 70/30, phân tầng theo TARGET
  4. Phân nhóm (binning) tối ưu: 20 nhóm phân vị -> gộp cho bad rate đơn điệu,
     mỗi nhóm >= 5% mẫu, tối đa 6 nhóm; tính WoE/IV chỉ trên tập train
  5. Chọn biến: IV >= 0.02, loại biến có |tương quan WoE| >= 0.6,
     hồi quy logistic, loại biến sai dấu / p-value > 0.05, tối đa 20 biến
  6. Quy đổi thang điểm: 600 điểm <=> odds tốt:xấu = 50:1, PDO = 20
  7. Kiểm định: AUC, Gini, KS, PSI điểm, CSI từng biến, bảng dải điểm

Cách chạy:
  python home_credit_scorecard.py --data "D:/home credit" --out output
Thư viện: pandas, numpy, scikit-learn, statsmodels (matplotlib nếu dùng --plots)
"""
import os
import json
import argparse
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ tham số
SEED = 42
TEST_SIZE = 0.30
BASE_SCORE, BASE_ODDS, PDO = 600, 50, 20
FINE_BINS = 20
MIN_BIN_SHARE = 0.05
MAX_BINS = 6
MIN_MISSING_SHARE = 0.01
RARE_CAT_SHARE = 0.01
IV_MIN = 0.02
CORR_MAX = 0.60
P_MAX = 0.05
MAX_VARS = 20
# Không đưa giới tính vào mô hình (rủi ro phân biệt đối xử trong cấp tín dụng)
EXCLUDE = {"SK_ID_CURR", "TARGET", "CODE_GENDER"}
SENTINEL = 365243  # giá trị "vô lý" Home Credit dùng thay cho thiếu dữ liệu ở cột DAYS_*


# ------------------------------------------------------------------ 1. dữ liệu
def read_application(data_dir):
    for name in ("application_train.csv", "application_tr.csv"):
        p = os.path.join(data_dir, name)
        if os.path.exists(p):
            return pd.read_csv(p)
    raise FileNotFoundError("Không thấy application_train.csv trong " + data_dir)


def engineer_application(app):
    a = app.copy()
    a["DAYS_EMPLOYED_ANOM"] = (a["DAYS_EMPLOYED"] == SENTINEL).astype(int)
    a.loc[a["DAYS_EMPLOYED"] == SENTINEL, "DAYS_EMPLOYED"] = np.nan
    a["AGE_YEARS"] = -a["DAYS_BIRTH"] / 365.25
    a["EMPLOYED_YEARS"] = -a["DAYS_EMPLOYED"] / 365.25
    a["YEARS_ID_PUBLISH"] = -a["DAYS_ID_PUBLISH"] / 365.25
    a["YEARS_REGISTRATION"] = -a["DAYS_REGISTRATION"] / 365.25
    a["YEARS_LAST_PHONE_CHANGE"] = -a["DAYS_LAST_PHONE_CHANGE"] / 365.25
    a["CREDIT_INCOME_RATIO"] = a["AMT_CREDIT"] / a["AMT_INCOME_TOTAL"]
    a["ANNUITY_INCOME_RATIO"] = a["AMT_ANNUITY"] / a["AMT_INCOME_TOTAL"]
    a["ANNUITY_CREDIT_RATIO"] = a["AMT_ANNUITY"] / a["AMT_CREDIT"]
    a["GOODS_CREDIT_RATIO"] = a["AMT_GOODS_PRICE"] / a["AMT_CREDIT"]
    a["EMPLOYED_AGE_RATIO"] = a["EMPLOYED_YEARS"] / a["AGE_YEARS"]
    a["INCOME_PER_PERSON"] = a["AMT_INCOME_TOTAL"] / a["CNT_FAM_MEMBERS"]
    a["DOC_COUNT"] = a.filter(like="FLAG_DOCUMENT_").sum(axis=1)
    drop = [c for c in a.columns if c.startswith("DAYS_") or c.startswith("FLAG_DOCUMENT_")]
    # Thông tin toà nhà có 3 bản (_AVG/_MODE/_MEDI) gần như trùng nhau: giữ _AVG
    drop += [c for c in a.columns
             if (c.endswith("_MODE") or c.endswith("_MEDI")) and a[c].dtype != object]
    a = a.drop(columns=drop)
    return a.replace([np.inf, -np.inf], np.nan)


def aggregate_bureau(data_dir):
    cols = ["SK_ID_CURR", "CREDIT_ACTIVE", "DAYS_CREDIT", "CREDIT_DAY_OVERDUE",
            "AMT_CREDIT_MAX_OVERDUE", "CNT_CREDIT_PROLONG", "AMT_CREDIT_SUM",
            "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_OVERDUE", "CREDIT_TYPE",
            "DAYS_CREDIT_ENDDATE"]
    b = pd.read_csv(os.path.join(data_dir, "bureau.csv"), usecols=cols)
    b["ACTIVE"] = (b["CREDIT_ACTIVE"] == "Active").astype(int)
    b["OVERDUE_NOW"] = (b["CREDIT_DAY_OVERDUE"] > 0).astype(int)
    b["IS_CARD"] = (b["CREDIT_TYPE"] == "Credit card").astype(int)
    b["IS_MICRO"] = (b["CREDIT_TYPE"] == "Microloan").astype(int)
    b["DEBT_ACT"] = b["AMT_CREDIT_SUM_DEBT"].where(b["ACTIVE"] == 1)
    b["CRED_ACT"] = b["AMT_CREDIT_SUM"].where(b["ACTIVE"] == 1)
    b["RECENT_2Y"] = (b["DAYS_CREDIT"] >= -730).astype(int)
    g = b.groupby("SK_ID_CURR")
    out = pd.DataFrame({
        "BUR_CNT": g.size(),
        "BUR_ACTIVE_CNT": g["ACTIVE"].sum(),
        "BUR_ACTIVE_RATIO": g["ACTIVE"].mean(),
        "BUR_NEW_2Y_CNT": g["RECENT_2Y"].sum(),
        "BUR_YEARS_SINCE_LAST": -g["DAYS_CREDIT"].max() / 365.25,
        "BUR_YEARS_SINCE_FIRST": -g["DAYS_CREDIT"].min() / 365.25,
        "BUR_OVERDUE_NOW_CNT": g["OVERDUE_NOW"].sum(),
        "BUR_MAX_OVERDUE_AMT": g["AMT_CREDIT_MAX_OVERDUE"].max(),
        "BUR_OVERDUE_SUM": g["AMT_CREDIT_SUM_OVERDUE"].sum(),
        "BUR_PROLONG_SUM": g["CNT_CREDIT_PROLONG"].sum(),
        "BUR_DEBT_ACTIVE_SUM": g["DEBT_ACT"].sum(min_count=1),
        "BUR_CREDIT_ACTIVE_SUM": g["CRED_ACT"].sum(min_count=1),
        "BUR_CARD_CNT": g["IS_CARD"].sum(),
        "BUR_MICRO_CNT": g["IS_MICRO"].sum(),
        "BUR_YEARS_TO_END_MAX": g["DAYS_CREDIT_ENDDATE"].max() / 365.25,
    })
    out["BUR_DEBT_CREDIT_RATIO"] = out["BUR_DEBT_ACTIVE_SUM"] / out["BUR_CREDIT_ACTIVE_SUM"]
    return out.replace([np.inf, -np.inf], np.nan)


def aggregate_previous(data_dir):
    cols = ["SK_ID_CURR", "NAME_CONTRACT_STATUS", "AMT_APPLICATION", "AMT_CREDIT",
            "DAYS_DECISION", "CNT_PAYMENT", "NAME_YIELD_GROUP", "RATE_DOWN_PAYMENT",
            "DAYS_TERMINATION", "NAME_CLIENT_TYPE"]
    p = pd.read_csv(os.path.join(data_dir, "previous_application.csv"), usecols=cols)
    p["APPROVED"] = (p["NAME_CONTRACT_STATUS"] == "Approved").astype(int)
    p["REFUSED"] = (p["NAME_CONTRACT_STATUS"] == "Refused").astype(int)
    p["REFUSED_2Y"] = ((p["REFUSED"] == 1) & (p["DAYS_DECISION"] >= -730)).astype(int)
    p["APP_CREDIT_RATIO"] = (p["AMT_APPLICATION"] / p["AMT_CREDIT"]).replace([np.inf, -np.inf], np.nan)
    p["HIGH_YIELD"] = (p["NAME_YIELD_GROUP"] == "high").astype(int)
    p["ACTIVE"] = ((p["APPROVED"] == 1) & (p["DAYS_TERMINATION"] == SENTINEL)).astype(int)
    p = p.sort_values(["SK_ID_CURR", "DAYS_DECISION"])
    g = p.groupby("SK_ID_CURR")
    out = pd.DataFrame({
        "PREV_CNT": g.size(),
        "PREV_APPROVED_CNT": g["APPROVED"].sum(),
        "PREV_REFUSED_CNT": g["REFUSED"].sum(),
        "PREV_REFUSED_RATIO": g["REFUSED"].mean(),
        "PREV_REFUSED_2Y_CNT": g["REFUSED_2Y"].sum(),
        "PREV_LAST_REFUSED": g["REFUSED"].last(),
        "PREV_YEARS_SINCE_LAST": -g["DAYS_DECISION"].max() / 365.25,
        "PREV_APP_CREDIT_RATIO_MEAN": g["APP_CREDIT_RATIO"].mean(),
        "PREV_CNT_PAYMENT_MEAN": g["CNT_PAYMENT"].mean(),
        "PREV_HIGH_YIELD_RATIO": g["HIGH_YIELD"].mean(),
        "PREV_DOWN_PAYMENT_MEAN": g["RATE_DOWN_PAYMENT"].mean(),
        "PREV_ACTIVE_CNT": g["ACTIVE"].sum(),
    })
    return out


def build_dataset(data_dir):
    app = engineer_application(read_application(data_dir))
    df = app.merge(aggregate_bureau(data_dir), left_on="SK_ID_CURR", right_index=True, how="left")
    df = df.merge(aggregate_previous(data_dir), left_on="SK_ID_CURR", right_index=True, how="left")
    # Khách không có dòng nào ở bureau / previous: để trống (NaN) -> nhóm "Missing"
    # riêng trong binning, nghĩa là "không có lịch sử"
    return df


# ------------------------------------------------------------------ 2. binning WoE
def _woe_iv(n, bad):
    n = np.asarray(n, float)
    bad = np.asarray(bad, float)
    good = n - bad
    k = len(n)
    dg = (good + 0.5) / (good.sum() + 0.5 * k)   # +0.5: tránh log(0)
    db = (bad + 0.5) / (bad.sum() + 0.5 * k)
    woe = np.log(dg / db)                         # WoE = ln(%tốt / %xấu): > 0 là rủi ro thấp
    return woe, (dg - db) * woe


def _merge(n, bad, mem, i):
    n = np.r_[n[:i], n[i] + n[i + 1], n[i + 2:]]
    bad = np.r_[bad[:i], bad[i] + bad[i + 1], bad[i + 2:]]
    mem = mem[:i] + [mem[i] + mem[i + 1]] + mem[i + 2:]
    return n, bad, mem


def _optimize(n, bad, mem, total, monotonic):
    n = np.asarray(n, float)
    bad = np.asarray(bad, float)
    while len(n) > 1 and (n == 0).any():                     # bỏ nhóm rỗng
        i = int(np.where(n == 0)[0][0])
        n, bad, mem = _merge(n, bad, mem, i if i < len(n) - 1 else i - 1)
    if monotonic and len(n) > 2:                             # bad rate đơn điệu
        x = np.arange(len(n))
        d = np.sign(np.polyfit(x, bad / n, 1, w=np.sqrt(n))[0]) or 1.0
        while len(n) > 1:
            diff = np.diff(bad / n) * d
            viol = np.where(diff < 0)[0]
            if len(viol) == 0:
                break
            i = int(viol[np.argmin(np.abs(diff[viol]))])
            n, bad, mem = _merge(n, bad, mem, i)
    while len(n) > 1 and (n / total).min() < MIN_BIN_SHARE:   # mỗi nhóm >= 5% mẫu
        i = int(np.argmin(n))
        r = bad / n
        if i == 0:
            j = 0
        elif i == len(n) - 1:
            j = i - 1
        else:
            j = i - 1 if abs(r[i] - r[i - 1]) <= abs(r[i] - r[i + 1]) else i
        n, bad, mem = _merge(n, bad, mem, j)
    while len(n) > MAX_BINS:                                  # tối đa 6 nhóm
        j = int(np.argmin(np.abs(np.diff(bad / n))))
        n, bad, mem = _merge(n, bad, mem, j)
    return n, bad, mem


def _fmt(v):
    if np.isinf(v):
        return "inf" if v > 0 else "-inf"
    return f"{v:.4g}"


def _finish(var, kind, labels, n, bad, n_miss, bad_miss, total, extra):
    has_miss_bin = n_miss > 0 and n_miss / total >= MIN_MISSING_SHARE
    if has_miss_bin:
        n_all = np.r_[n, n_miss]
        bad_all = np.r_[bad, bad_miss]
        labels = labels + ["Missing"]
    else:
        n_all, bad_all = n.copy(), bad.copy()
        if n_miss > 0:   # missing quá ít: gộp vào nhóm có bad rate gần nhất
            j = int(np.argmin(np.abs(bad / n - bad_miss / n_miss)))
            n_all[j] += n_miss
            bad_all[j] += bad_miss
            labels = labels.copy()
            labels[j] = labels[j] + " + Missing"
            extra["miss_to"] = j
        else:
            extra["miss_to"] = int(np.argmax(n))
    woe, iv = _woe_iv(n_all, bad_all)
    tab = pd.DataFrame({"variable": var, "bin": labels, "n": n_all.astype(int),
                        "bad": bad_all.astype(int), "share": n_all / total,
                        "bad_rate": bad_all / n_all, "woe": woe, "iv": iv})
    res = {"var": var, "type": kind, "woe": woe, "iv": float(iv.sum()), "table": tab,
           "has_miss_bin": bool(has_miss_bin)}
    res.update(extra)
    return res


def bin_numeric(x, y):
    total = len(x)
    miss = x.isna().values
    xv = x.values[~miss].astype(float)
    yv = y.values[~miss].astype(float)
    inner = np.unique(np.quantile(xv, np.linspace(0, 1, FINE_BINS + 1)[1:-1]))
    k = len(inner) + 1
    idx = np.searchsorted(inner, xv, side="left")          # nhóm (a, b]
    n = np.bincount(idx, minlength=k).astype(float)
    bad = np.bincount(idx, weights=yv, minlength=k)
    n, bad, mem = _optimize(n, bad, [[i] for i in range(k)], total, monotonic=True)
    full = np.r_[-np.inf, inner, np.inf]
    new_inner = np.array([full[m[-1] + 1] for m in mem[:-1]])
    edges = np.r_[-np.inf, new_inner, np.inf]
    labels = [f"({_fmt(edges[i])}, {_fmt(edges[i + 1])}]" for i in range(len(n))]
    return _finish(x.name, "num", labels, n, bad, miss.sum(), y.values[miss].sum(), total,
                   {"inner": new_inner})


def bin_categorical(x, y):
    total = len(x)
    s = x.astype(object).where(x.notna(), "Missing").astype(str)
    st = pd.DataFrame({"s": s.values, "y": y.values}).groupby("s")["y"].agg(["size", "sum"])
    rare = set(st.index[st["size"] / total < RARE_CAT_SHARE])
    s2 = s.where(~s.isin(rare), "Khác")
    st = pd.DataFrame({"s": s2.values, "y": y.values}).groupby("s")["y"].agg(["size", "sum"])
    st["rate"] = st["sum"] / st["size"]
    st = st.sort_values("rate")
    mem = [[c] for c in st.index]
    n, bad, mem = _optimize(st["size"].values, st["sum"].values, mem, total, monotonic=False)
    mapping = {c: i for i, m in enumerate(mem) for c in m}
    for c in rare:
        mapping[c] = mapping["Khác"]
    labels = [", ".join(m) for m in mem]
    res = _finish(x.name, "cat", labels, n, bad, 0, 0, total, {"mapping": mapping})
    return res


def fit_bins(train, features):
    bins = {}
    for v in features:
        x, y = train[v], train["TARGET"]
        if x.dtype == object:
            bins[v] = bin_categorical(x, y)
        else:
            bins[v] = bin_numeric(x, y)
    return bins


def bin_index(x, b):
    """Chỉ số nhóm của từng quan sát (dùng cho WoE, điểm, CSI)."""
    if b["type"] == "num":
        miss = x.isna().values
        idx = np.searchsorted(b["inner"], x.values.astype(float), side="left")
        idx[miss] = len(b["inner"]) + 1 if b["has_miss_bin"] else b["miss_to"]
        return idx
    s = x.astype(object).where(x.notna(), "Missing").astype(str)
    # hạng mục chưa gặp ở train -> nhóm lớn nhất
    default = int(b["table"]["n"].values.argmax())
    return s.map(b["mapping"]).fillna(default).astype(int).values


def apply_woe(df, bins, variables):
    return pd.DataFrame({v: bins[v]["woe"][bin_index(df[v], bins[v])] for v in variables},
                        index=df.index)


# ------------------------------------------------------------------ 3. chọn biến + logistic
def filter_features(bins, woe_train):
    iv = pd.Series({v: b["iv"] for v, b in bins.items()}).sort_values(ascending=False)
    cand = [v for v in iv.index if iv[v] >= IV_MIN]
    corr = woe_train[cand].corr().abs()
    keep = []
    for v in cand:                     # duyệt từ IV cao xuống, bỏ biến tương quan với biến đã giữ
        if all(corr.loc[v, k] < CORR_MAX for k in keep):
            keep.append(v)
    return iv, cand, keep


def _logit(y, X):
    return sm.Logit(y, sm.add_constant(X)).fit(disp=0, maxiter=200)


def fit_model(woe_train, y, variables, log=print):
    v = list(variables)

    def clean(v):
        while True:
            m = _logit(y, woe_train[v])
            coef, p = m.params.drop("const"), m.pvalues.drop("const")
            # Với WoE = ln(tốt/xấu), hệ số trên logit(xấu) phải âm
            if (coef > 0).any():
                d = coef.idxmax()
                log(f"  loại {d}: sai dấu (coef={coef[d]:.3f})")
                v.remove(d)
                continue
            if (p > P_MAX).any():
                d = p.idxmax()
                log(f"  loại {d}: p-value={p[d]:.3f}")
                v.remove(d)
                continue
            return m, v

    m, v = clean(v)
    if len(v) > MAX_VARS:
        z = (m.params / m.bse).drop("const").abs().sort_values(ascending=False)
        log(f"  {len(v)} biến > {MAX_VARS}: giữ {MAX_VARS} biến có |z| (Wald) lớn nhất")
        v = list(z.index[:MAX_VARS])
        m, v = clean(v)
    return m, v


# ------------------------------------------------------------------ 4. thang điểm
def scaling():
    factor = PDO / np.log(2)
    offset = BASE_SCORE - factor * np.log(BASE_ODDS)
    return factor, offset


def build_scorecard(model, bins, variables):
    factor, offset = scaling()
    b0, k = model.params["const"], len(variables)
    rows = []
    for v in variables:
        b = model.params[v]
        t = bins[v]["table"]
        for _, r in t.iterrows():
            pts = offset / k - factor * (b0 / k + b * r["woe"])
            rows.append({"variable": v, "bin": r["bin"], "n_train": int(r["n"]),
                         "share": r["share"], "bad_rate": r["bad_rate"], "woe": r["woe"],
                         "coef": b, "points": int(round(pts))})
    return pd.DataFrame(rows)


def score(df, bins, model, variables):
    factor, offset = scaling()
    b0, k = model.params["const"], len(variables)
    total = np.zeros(len(df))
    for v in variables:
        w = bins[v]["woe"][bin_index(df[v], bins[v])]
        total += np.round(offset / k - factor * (b0 / k + model.params[v] * w))
    return total


# ------------------------------------------------------------------ 5. kiểm định
def metrics(y, s):
    auc = roc_auc_score(y, -s)                 # điểm cao = rủi ro thấp
    fpr, tpr, _ = roc_curve(y, -s)
    return {"AUC": auc, "Gini": 2 * auc - 1, "KS": float(np.max(tpr - fpr))}


def psi(expected, actual, edges):
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def score_bands(y, s, edges):
    band = pd.cut(s, edges, include_lowest=True)
    t = pd.DataFrame({"band": band, "y": y}).groupby("band", observed=False)["y"].agg(["size", "sum"])
    t.columns = ["n", "bad"]
    t["good"] = t["n"] - t["bad"]
    t["bad_rate"] = t["bad"] / t["n"]
    t["share"] = t["n"] / t["n"].sum()
    t["cum_bad_capture"] = t["bad"].cumsum() / t["bad"].sum()     # từ dải điểm thấp nhất
    t["cum_good"] = t["good"].cumsum() / t["good"].sum()
    t["odds_good_bad"] = t["good"] / t["bad"].replace(0, np.nan)
    return t.reset_index().assign(band=lambda d: d["band"].astype(str))


def csi(train, test, bins, variables):
    out = {}
    for v in variables:
        k = len(bins[v]["woe"])
        e = np.bincount(bin_index(train[v], bins[v]), minlength=k) / len(train)
        a = np.bincount(bin_index(test[v], bins[v]), minlength=k) / len(test)
        e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
        out[v] = float(np.sum((a - e) * np.log(a / e)))
    return pd.Series(out, name="CSI")


# ------------------------------------------------------------------ chạy toàn bộ
def run(data_dir, out_dir, log=print):
    os.makedirs(out_dir, exist_ok=True)
    df = build_dataset(data_dir)
    log(f"Dữ liệu: {df.shape[0]} hồ sơ, {df.shape[1]} cột, tỷ lệ vỡ nợ {df['TARGET'].mean():.4f}")
    features = [c for c in df.columns if c not in EXCLUDE]
    train, test = train_test_split(df, test_size=TEST_SIZE, stratify=df["TARGET"],
                                   random_state=SEED)
    bins = fit_bins(train, features)
    woe_tr = apply_woe(train, bins, features)
    iv, cand, keep = filter_features(bins, woe_tr)
    log(f"Biến ứng viên {len(features)} | IV >= {IV_MIN}: {len(cand)} | sau lọc tương quan: {len(keep)}")
    model, final = fit_model(woe_tr, train["TARGET"], keep, log)
    log(f"Mô hình cuối: {len(final)} biến")
    card = build_scorecard(model, bins, final)
    s_tr = score(train, bins, model, final)
    s_te = score(test, bins, model, final)
    m_tr, m_te = metrics(train["TARGET"], s_tr), metrics(test["TARGET"], s_te)
    dec = np.unique(np.quantile(s_tr, np.linspace(0, 1, 11)))
    dec[0], dec[-1] = -np.inf, np.inf
    m_te["PSI_score"] = psi(s_tr, s_te, dec)
    bands = score_bands(test["TARGET"].values, s_te, dec)
    csi_s = csi(train, test, bins, final)
    log(f"Train: {m_tr}\nTest : {m_te}")

    iv_tab = pd.DataFrame({"IV": iv, "selected_IV_filter": iv.index.isin(cand),
                           "kept_after_corr": iv.index.isin(keep), "in_model": iv.index.isin(final)})
    iv_tab.index.name = "variable"
    iv_tab.to_csv(os.path.join(out_dir, "iv_all_variables.csv"), encoding="utf-8-sig")
    pd.concat([bins[v]["table"] for v in final]).to_csv(
        os.path.join(out_dir, "binning_model_variables.csv"), index=False, encoding="utf-8-sig")
    card.to_csv(os.path.join(out_dir, "scorecard.csv"), index=False, encoding="utf-8-sig")
    coef = pd.DataFrame({"coef": model.params, "std_err": model.bse, "z": model.params / model.bse,
                         "p_value": model.pvalues})
    coef = coef.join(iv.rename("IV")).join(csi_s)
    coef.index.name = "variable"
    coef.to_csv(os.path.join(out_dir, "model_coefficients.csv"), encoding="utf-8-sig")
    bands.to_csv(os.path.join(out_dir, "score_bands_test.csv"), index=False, encoding="utf-8-sig")
    factor, offset = scaling()
    summary = {"n_total": int(len(df)), "n_train": int(len(train)), "n_test": int(len(test)),
               "bad_rate": float(df["TARGET"].mean()), "n_candidates": len(features),
               "n_iv_pass": len(cand), "n_after_corr": len(keep), "n_final": len(final),
               "final_variables": final, "train": m_tr, "test": m_te,
               "scaling": {"base_score": BASE_SCORE, "base_odds": BASE_ODDS, "pdo": PDO,
                           "factor": factor, "offset": offset},
               "score_test": {"min": float(s_te.min()), "median": float(np.median(s_te)),
                              "max": float(s_te.max())}}
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return dict(df=df, train=train, test=test, bins=bins, iv=iv, cand=cand, keep=keep,
                model=model, final=final, card=card, s_tr=s_tr, s_te=s_te, bands=bands,
                csi=csi_s, summary=summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Scorecard Home Credit")
    ap.add_argument("--data", default="D:/home credit", help="thư mục chứa các file CSV")
    ap.add_argument("--out", default="output", help="thư mục ghi kết quả")
    a = ap.parse_args()
    run(a.data, a.out)
