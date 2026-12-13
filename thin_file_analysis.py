# -*- coding: utf-8 -*-
"""
Scorecard cho nhóm "hồ sơ mỏng": dữ liệu thay thế đáng giá bao nhiêu?
=====================================================================
Mở rộng của home_credit_scorecard.py (dùng lại toàn bộ cách chia nhóm, WoE, chọn biến
và quy đổi điểm của file đó).

Câu hỏi
  1. Nếu bỏ toàn bộ biến lịch sử tín dụng (giả lập khách chưa từng vay, không có dữ liệu
     CIC/bureau), mô hình mất bao nhiêu Gini?
  2. Dữ liệu thay thế (điện thoại, mạng lưới xã hội, nơi ở, hành vi nộp hồ sơ) lấy lại
     được bao nhiêu phần Gini bị mất? (khoảng tin cậy 95% bằng bootstrap ghép cặp)
  3. Mô hình có bất lợi cho nhóm thu nhập thấp hay không (tỷ lệ duyệt, cơ hội ngang nhau
     cho khách tốt, độ khớp xác suất vỡ nợ)?

Chuỗi mô hình (cùng quy trình, cùng tập train/test)
  M1 Cơ bản                              : hồ sơ vay truyền thống
  M2 Cơ bản + thay thế                   : mô hình cho hồ sơ mỏng
  M3 Cơ bản + thay thế + lịch sử tín dụng: chưa có điểm bên ngoài
  M4 Đầy đủ                              : M3 + EXT_SOURCE_1/2/3 (= scorecard gốc)
  M5 Cơ bản + thay thế + điểm bên ngoài  : kịch bản mua được điểm từ bên thứ ba
  M2c Hồ sơ mỏng, hiệu chỉnh theo nhóm thu nhập: M2 + hồi quy logistic lại trên train
      với logit(PD) và cờ thu nhập thấp (chỉ dùng trong phần công bằng)

Tỷ lệ khôi phục = (Gini M2 - Gini M1) / (Gini M4 - Gini M1)

Cách chạy:
  python thin_file_analysis.py --data "D:/home credit" --out output/thin_file
"""
import os
import json
import argparse

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve

import home_credit_scorecard as hc

N_BOOT = 500
APPROVAL_RATE = 0.80     # duyệt 80% hồ sơ (ngưỡng PD đặt trên tập train của từng mô hình)
LOW_INCOME_Q = 0.25      # nhóm thu nhập thấp: AMT_INCOME_TOTAL <= phân vị 25% của tập train

# ------------------------------------------------------------------ nhóm biến
HISTORY_PREFIX = ("BUR_", "PREV_", "AMT_REQ_CREDIT_BUREAU_")
EXTERNAL = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
ALT_GROUPS = {
    "Điện thoại và email": ["FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE", "FLAG_CONT_MOBILE",
                            "FLAG_PHONE", "FLAG_EMAIL", "YEARS_LAST_PHONE_CHANGE"],
    "Mạng lưới xã hội": ["OBS_30_CNT_SOCIAL_CIRCLE", "DEF_30_CNT_SOCIAL_CIRCLE",
                         "OBS_60_CNT_SOCIAL_CIRCLE", "DEF_60_CNT_SOCIAL_CIRCLE"],
    "Nơi ở và khu vực": ["REGION_POPULATION_RELATIVE", "REGION_RATING_CLIENT",
                         "REGION_RATING_CLIENT_W_CITY", "REG_REGION_NOT_LIVE_REGION",
                         "REG_REGION_NOT_WORK_REGION", "LIVE_REGION_NOT_WORK_REGION",
                         "REG_CITY_NOT_LIVE_CITY", "REG_CITY_NOT_WORK_CITY",
                         "LIVE_CITY_NOT_WORK_CITY", "FONDKAPREMONT_MODE", "HOUSETYPE_MODE",
                         "WALLSMATERIAL_MODE", "EMERGENCYSTATE_MODE"],   # + các cột *_AVG
    "Hành vi nộp hồ sơ và giấy tờ": ["WEEKDAY_APPR_PROCESS_START", "HOUR_APPR_PROCESS_START",
                                     "NAME_TYPE_SUITE", "DOC_COUNT", "YEARS_ID_PUBLISH",
                                     "YEARS_REGISTRATION"],
}
INCOME_VARS = ["AMT_INCOME_TOTAL", "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO",
               "INCOME_PER_PERSON", "NAME_INCOME_TYPE"]

MODELS = [
    ("M1", "Cơ bản", {"basic"}),
    ("M2", "Cơ bản + thay thế", {"basic", "alt"}),
    ("M3", "Cơ bản + thay thế + lịch sử tín dụng", {"basic", "alt", "history"}),
    ("M4", "Đầy đủ (+ điểm bên ngoài)", {"basic", "alt", "history", "external"}),
    ("M5", "Cơ bản + thay thế + điểm bên ngoài", {"basic", "alt", "external"}),
]
EXTRA_LABELS = {"M2c": "Hồ sơ mỏng, hiệu chỉnh theo nhóm thu nhập"}


def feature_groups(features):
    """Trả về DataFrame: biến, nhóm lớn (basic/alt/history/external), nhóm chi tiết."""
    alt_map = {v: g for g, vs in ALT_GROUPS.items() for v in vs}
    rows = []
    for v in features:
        if v.startswith(HISTORY_PREFIX):
            kind, sub = "history", ("Hồ sơ vay cũ tại Home Credit" if v.startswith("PREV_")
                                    else "Lịch sử tín dụng ở tổ chức khác (bureau)")
        elif v in EXTERNAL:
            kind, sub = "external", "Điểm tín dụng bên ngoài"
        elif v in alt_map:
            kind, sub = "alt", alt_map[v]
        elif v.endswith("_AVG"):
            kind, sub = "alt", "Nơi ở và khu vực"
        else:
            kind, sub = "basic", "Hồ sơ vay cơ bản"
        rows.append({"variable": v, "kind": kind, "subgroup": sub})
    return pd.DataFrame(rows)


def spec_features(groups, spec):
    kinds = {k for k in spec if not k.startswith("-")}
    feats = groups.loc[groups["kind"].isin(kinds), "variable"].tolist()
    if "-income" in spec:
        feats = [v for v in feats if v not in INCOME_VARS]
    return feats


# ------------------------------------------------------------------ mô hình
def fit_one(feats, bins, woe_tr, woe_te, train, test, log):
    sub = {v: bins[v] for v in feats}
    iv, cand, keep = hc.filter_features(sub, woe_tr[feats])
    model, final = hc.fit_model(woe_tr, train["TARGET"], keep, log)
    pd_tr = model.predict(sm.add_constant(woe_tr[final], has_constant="add")).values
    pd_te = model.predict(sm.add_constant(woe_te[final], has_constant="add")).values
    s_te = hc.score(test, bins, model, final)
    return {"model": model, "final": final, "n_cand": len(feats), "n_iv": len(cand),
            "n_keep": len(keep), "pd_tr": pd_tr, "pd_te": pd_te, "s_te": s_te}


def recalibrate_by_group(pd_tr, y_tr, low_tr, pd_te, low_te):
    """Hiệu chỉnh PD: logit(PD mới) = a + b*logit(PD) + c*[thu nhập thấp], ước lượng trên train."""
    lt = lambda p: np.log(p / (1 - p))
    X_tr = sm.add_constant(np.column_stack([lt(pd_tr), low_tr.astype(float)]))
    X_te = sm.add_constant(np.column_stack([lt(pd_te), low_te.astype(float)]), has_constant="add")
    m = sm.Logit(y_tr, X_tr).fit(disp=0)
    return m.predict(X_tr), m.predict(X_te), m.params


def gini(y, p):
    return 2 * roc_auc_score(y, p) - 1


def ks(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


# ------------------------------------------------------------------ công bằng
def group_metrics(y, p, approve, mask):
    y, p, a = y[mask], p[mask], approve[mask]
    return {"n": int(mask.sum()), "default_rate": y.mean(), "mean_pd": p.mean(),
            "calib_ratio": p.mean() / y.mean(), "approval_rate": a.mean(),
            "approval_rate_good": a[y == 0].mean(), "reject_rate_bad": 1 - a[y == 1].mean(),
            "default_rate_approved": y[a].mean(), "gini": gini(y, p)}


def fairness_stats(y, p, approve, low):
    lo, hi = group_metrics(y, p, approve, low), group_metrics(y, p, approve, ~low)
    return lo, hi, {"AIR": lo["approval_rate"] / hi["approval_rate"],
                    "EO_ratio": lo["approval_rate_good"] / hi["approval_rate_good"],
                    "EO_gap": lo["approval_rate_good"] - hi["approval_rate_good"]}


# ------------------------------------------------------------------ chạy toàn bộ
def run(data_dir, out_dir, log=print, n_boot=N_BOOT):
    os.makedirs(out_dir, exist_ok=True)
    df = hc.build_dataset(data_dir)
    if len(df) != 307511:   # số dòng của application_train trên Kaggle
        log(f"CẢNH BÁO: đọc được {len(df)} dòng thay vì 307511 - kiểm tra lại file dữ liệu")
    features = [c for c in df.columns if c not in hc.EXCLUDE]
    train, test = train_test_split(df, test_size=hc.TEST_SIZE, stratify=df["TARGET"],
                                   random_state=hc.SEED)
    groups = feature_groups(features)
    bins = hc.fit_bins(train, features)
    woe_tr = hc.apply_woe(train, bins, features)
    woe_te = hc.apply_woe(test, bins, features)
    groups["iv"] = groups["variable"].map(lambda v: bins[v]["iv"])
    y_tr, y_te = train["TARGET"].values, test["TARGET"].values

    fits = {}
    for code, label, spec in MODELS:
        log(f"{code} {label}")
        fits[code] = fit_one(spec_features(groups, spec), bins, woe_tr, woe_te, train, test,
                             lambda s: log("  " + s.strip()))
        groups[code] = groups["variable"].isin(fits[code]["final"])

    # công bằng: nhóm thu nhập thấp (ngưỡng lấy trên train)
    inc_cut = float(train["AMT_INCOME_TOTAL"].quantile(LOW_INCOME_Q))
    low = (test["AMT_INCOME_TOTAL"] <= inc_cut).values
    low_tr = (train["AMT_INCOME_TOTAL"] <= inc_cut).values
    adj_tr, adj_te, adj_params = recalibrate_by_group(fits["M2"]["pd_tr"], y_tr, low_tr,
                                                      fits["M2"]["pd_te"], low)
    fits["M2c"] = {**fits["M2"], "pd_tr": np.asarray(adj_tr), "pd_te": np.asarray(adj_te)}
    labels = {**{m[0]: m[1] for m in MODELS}, **EXTRA_LABELS}

    # --- 1. Gini từng mô hình + bootstrap ghép cặp trên tập test
    codes = [m[0] for m in MODELS] + list(EXTRA_LABELS)
    point = {c: gini(y_te, fits[c]["pd_te"]) for c in codes}

    # nhóm khách thực sự không có lịch sử bureau
    no_bur = test["BUR_CNT"].isna().values
    no_both = no_bur & test["PREV_CNT"].isna().values
    cuts = {c: float(np.quantile(fits[c]["pd_tr"], APPROVAL_RATE)) for c in codes}
    approve = {c: fits[c]["pd_te"] <= cuts[c] for c in codes}

    rng = np.random.default_rng(hc.SEED)
    n = len(y_te)
    boot = {c: [] for c in codes}
    boot_nb = {c: [] for c in codes}
    boot_fair = {c: {"AIR": [], "EO_gap": []} for c in codes}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, lb = y_te[idx], low[idx]
        for c in codes:
            pb, ab = fits[c]["pd_te"][idx], approve[c][idx]
            boot[c].append(gini(yb, pb))
            nb = no_bur[idx]
            boot_nb[c].append(gini(yb[nb], pb[nb]))
            g, h = ab[lb], ab[~lb]
            gg, hg = ab[lb & (yb == 0)], ab[~lb & (yb == 0)]
            boot_fair[c]["AIR"].append(g.mean() / h.mean())
            boot_fair[c]["EO_gap"].append(gg.mean() - hg.mean())
    boot = {c: np.array(v) for c, v in boot.items()}
    ci = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))

    comp = []
    for code in codes:
        f, label = fits[code], labels[code]
        comp.append({"model": code, "label": label, "n_candidates": f["n_cand"],
                     "n_vars": len(f["final"]), "gini_test": point[code],
                     "gini_ci_low": ci(boot[code])[0], "gini_ci_high": ci(boot[code])[1],
                     "auc_test": (point[code] + 1) / 2, "ks_test": ks(y_te, f["pd_te"]),
                     "gini_no_bureau": gini(y_te[no_bur], f["pd_te"][no_bur]),
                     "gini_no_bureau_ci_low": ci(boot_nb[code])[0],
                     "gini_no_bureau_ci_high": ci(boot_nb[code])[1],
                     "gini_no_history": gini(y_te[no_both], f["pd_te"][no_both]),
                     "variables": ", ".join(f["final"])})
    comp = pd.DataFrame(comp)

    def recovery(num, base="M1", top="M4"):
        r = (boot[num] - boot[base]) / (boot[top] - boot[base])
        return (point[num] - point[base]) / (point[top] - point[base]), ci(r)

    rec_rows = []
    for name, num, top in [("Dữ liệu thay thế (M2) so với khoảng cách M1 → M4", "M2", "M4"),
                           ("Thay thế + điểm bên ngoài (M5) so với M1 → M4", "M5", "M4"),
                           ("Dữ liệu thay thế (M2) so với khoảng cách M1 → M3", "M2", "M3")]:
        r, (lo_, hi_) = recovery(num, top=top)
        rec_rows.append({"scenario": name, "recovery": r, "ci_low": lo_, "ci_high": hi_})
    diff = boot["M4"] - boot["M2"]
    rec_rows.append({"scenario": "Gini mất đi khi chỉ có hồ sơ mỏng (M4 - M2)",
                     "recovery": point["M4"] - point["M2"], "ci_low": ci(diff)[0],
                     "ci_high": ci(diff)[1]})
    rec = pd.DataFrame(rec_rows)

    sub = pd.DataFrame([
        {"subgroup": "Toàn bộ tập test", "n": n, "default_rate": y_te.mean()},
        {"subgroup": "Không có dữ liệu bureau", "n": int(no_bur.sum()),
         "default_rate": y_te[no_bur].mean()},
        {"subgroup": "Không có bureau và không có hồ sơ cũ", "n": int(no_both.sum()),
         "default_rate": y_te[no_both].mean()}])

    # --- 3. công bằng
    fair_rows = []
    for code in codes:
        label = labels[code]
        lo_m, hi_m, ratios = fairness_stats(y_te, fits[code]["pd_te"], approve[code], low)
        for gname, m in [("Thu nhập thấp", lo_m), ("Còn lại", hi_m)]:
            fair_rows.append({"model": code, "label": label, "group": gname, **m})
        fair_rows.append({"model": code, "label": label, "group": "Tỷ số / chênh lệch",
                          "AIR": ratios["AIR"], "AIR_ci_low": ci(boot_fair[code]["AIR"])[0],
                          "AIR_ci_high": ci(boot_fair[code]["AIR"])[1],
                          "EO_ratio": ratios["EO_ratio"], "EO_gap": ratios["EO_gap"],
                          "EO_gap_ci_low": ci(boot_fair[code]["EO_gap"])[0],
                          "EO_gap_ci_high": ci(boot_fair[code]["EO_gap"])[1],
                          "income_vars_in_model": ", ".join(v for v in fits[code]["final"]
                                                            if v in INCOME_VARS)})
    fair = pd.DataFrame(fair_rows)

    edges = np.unique(train["AMT_INCOME_TOTAL"].quantile(np.linspace(0, 1, 6)).values)
    edges[0], edges[-1] = -np.inf, np.inf
    quint = pd.cut(test["AMT_INCOME_TOTAL"], edges, labels=False, include_lowest=True).values
    q_rows = []
    for code in codes:
        for q in np.unique(quint):
            m = quint == q
            yy, pp, aa = y_te[m], fits[code]["pd_te"][m], approve[code][m]
            q_rows.append({"model": code, "income_group": f"Q{q + 1}",
                           "income_from": float(edges[q]), "income_to": float(edges[q + 1]),
                           "n": int(m.sum()), "default_rate": yy.mean(), "mean_pd": pp.mean(),
                           "approval_rate": aa.mean(), "approval_rate_good": aa[yy == 0].mean()})
    quint_df = pd.DataFrame(q_rows)

    groups.to_csv(os.path.join(out_dir, "feature_groups.csv"), index=False, encoding="utf-8-sig")
    comp.to_csv(os.path.join(out_dir, "model_comparison.csv"), index=False, encoding="utf-8-sig")
    rec.to_csv(os.path.join(out_dir, "recovery.csv"), index=False, encoding="utf-8-sig")
    sub.to_csv(os.path.join(out_dir, "subgroups.csv"), index=False, encoding="utf-8-sig")
    fair.to_csv(os.path.join(out_dir, "fairness_low_income.csv"), index=False, encoding="utf-8-sig")
    quint_df.to_csv(os.path.join(out_dir, "fairness_by_income_quintile.csv"), index=False,
                    encoding="utf-8-sig")
    summary = {"n_boot": n_boot, "approval_rate": APPROVAL_RATE,
               "low_income_cutoff": inc_cut, "low_income_share_test": float(low.mean()),
               "gini": point, "pd_cutoffs": cuts,
               "recalibration_params_M2c": [float(v) for v in adj_params]}
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    return dict(df=df, train=train, test=test, bins=bins, groups=groups, fits=fits, comp=comp,
                boot_nb=boot_nb, no_bur=no_bur, labels=labels, codes=codes,
                rec=rec, sub=sub, fair=fair, quint=quint_df, boot=boot, low=low, approve=approve,
                summary=summary)


# ------------------------------------------------------------------ hình
def make_figures(T, fig_dir):
    """Hai hình: thang Gini của chuỗi mô hình, và công bằng theo nhóm thu nhập."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    os.makedirs(fig_dir, exist_ok=True)
    rc = {"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9,
          "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 8, "legend.fontsize": 8,
          "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
          "axes.titlelocation": "left", "savefig.dpi": 300, "savefig.bbox": "tight"}
    ACC, GREY, ORANGE = "#1f4e9c", "#6b6b6b", "#b5561a"
    comp = T["comp"].set_index("model")
    sub = T["sub"].set_index("subgroup")
    rec = T["rec"].iloc[0]
    paths = {}
    with plt.rc_context(rc):
        # --- hình 1: Gini
        order = ["M1", "M2", "M3", "M4", "M5"]
        names = {"M1": "M1  Hồ sơ cơ bản", "M2": "M2  Cơ bản + dữ liệu thay thế",
                 "M3": "M3  M2 + lịch sử tín dụng", "M4": "M4  M3 + điểm bên ngoài (đầy đủ)",
                 "M5": "M5  M2 + điểm bên ngoài"}
        fig, ax = plt.subplots(figsize=(6.6, 3.0))
        ys = np.arange(len(order))[::-1].astype(float)
        for y, c in zip(ys, order):
            r = comp.loc[c]
            col = ACC if c == "M2" else GREY
            ax.errorbar(r.gini_test, y + 0.13, xerr=[[r.gini_test - r.gini_ci_low],
                        [r.gini_ci_high - r.gini_test]], fmt="o", color=col, ms=6, capsize=2,
                        lw=1.2)
            ax.errorbar(r.gini_no_bureau, y - 0.13, xerr=[[r.gini_no_bureau - r.gini_no_bureau_ci_low],
                        [r.gini_no_bureau_ci_high - r.gini_no_bureau]], fmt="D", mfc="white",
                        color=col, ms=5, capsize=2, lw=1.0)
        for c in ("M1", "M4"):
            ax.axvline(comp.loc[c, "gini_test"], color="#b0b0b0", ls=":", lw=0.9, zorder=0)
        ax.set_yticks(ys)
        ax.set_yticklabels([names[c] for c in order])
        ax.get_yticklabels()[1].set_color(ACC)
        ax.set_xlim(0.24, 0.56)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_xlabel("Gini trên tập test (thanh ngang: khoảng tin cậy 95%, bootstrap 500 lần)")
        y2 = ys[order.index("M2")]
        ax.annotate(f"lấy lại {rec.recovery:.0%} (KTC 95%: {rec.ci_low:.0%}–{rec.ci_high:.0%})\n"
                    "khoảng cách Gini giữa M1 và M4",
                    xy=(comp.loc["M2", "gini_ci_high"] + 0.004, y2 + 0.13),
                    xytext=(0.375, y2 + 0.05), fontsize=8, color=ACC, va="center",
                    arrowprops=dict(arrowstyle="-", color=ACC, lw=0.6))
        n_all = int(sub.loc["Toàn bộ tập test", "n"])
        n_nb = int(sub.loc["Không có dữ liệu bureau", "n"])
        h = [Line2D([], [], marker="o", color=GREY, ls="", ms=6,
                    label=f"Toàn bộ tập test ({n_all:,} hồ sơ)".replace(",", ".")),
             Line2D([], [], marker="D", color=GREY, mfc="white", ls="", ms=5,
                    label=f"Khách không có dữ liệu bureau ({n_nb:,})".replace(",", "."))]
        ax.legend(handles=h, loc="upper right")
        ax.set_title("Dữ liệu thay thế chỉ lấy lại khoảng 1/5 sức dự báo bị mất")
        p1 = os.path.join(fig_dir, "thin_file_gini.png")
        fig.savefig(p1)
        paths["gini"] = (fig, p1)

        # --- hình 2: công bằng theo ngũ phân vị thu nhập
        q = T["quint"]
        first = q[q.model == "M2"].sort_values("income_group")
        def lab(r):
            if np.isinf(r.income_from):
                return f"{r.income_group}\n≤ {r.income_to / 1000:.0f}k"
            if np.isinf(r.income_to):
                return f"{r.income_group}\n> {r.income_from / 1000:.0f}k"
            return f"{r.income_group}\n{r.income_from / 1000:.0f}–{r.income_to / 1000:.0f}k"
        xl = [lab(r) for r in first.itertuples()]
        x = np.arange(len(xl))
        series = [("M4", "Đầy đủ (M4)", GREY, "s", "-"), ("M2", "Hồ sơ mỏng (M2)", ACC, "o", "-"),
                  ("M2c", "Hồ sơ mỏng, hiệu chỉnh theo thu nhập (M2c)", ORANGE, "^", "--")]
        fig2, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
        for code, name, col, mk, ls in series:
            d = q[q.model == code].sort_values("income_group")
            a1.plot(x, d.approval_rate_good * 100, marker=mk, color=col, ls=ls, lw=1.5, ms=5,
                    label=name)
            a2.plot(x, d.mean_pd / d.default_rate, marker=mk, color=col, ls=ls, lw=1.5, ms=5)
        a2.axhline(1, color="#b0b0b0", ls=":", lw=0.9, zorder=0)
        a2.text(x[-1] + 0.2, 1.003, "dự báo đúng", fontsize=7, color=GREY, ha="right", va="bottom")
        for a in (a1, a2):
            a.set_xticks(x)
            a.set_xticklabels(xl)
            a.set_xlabel("Nhóm thu nhập (ngũ phân vị trên tập train)")
            a.margins(x=0.06)
        a1.set_ylabel("Tỷ lệ được duyệt trong khách tốt (%)")
        a2.set_ylabel("PD dự báo / tỷ lệ vỡ nợ thực tế")
        a1.set_title("a   Khách tốt thu nhập thấp được duyệt ít hơn", loc="left")
        a2.set_title("b   Mô hình hồ sơ mỏng thổi phồng rủi ro\n     của nhóm thu nhập thấp", loc="left")
        fig2.tight_layout(w_pad=2.0)
        h2, l2 = a1.get_legend_handles_labels()
        fig2.legend(h2, l2, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0))
        p2 = os.path.join(fig_dir, "thin_file_fairness.png")
        fig2.savefig(p2)
        paths["fairness"] = (fig2, p2)
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phân tích hồ sơ mỏng – Home Credit")
    ap.add_argument("--data", default="D:/home credit")
    ap.add_argument("--out", default="output/thin_file")
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--figures", default="figures", help="thư mục lưu hình")
    a = ap.parse_args()
    res = run(a.data, a.out, n_boot=a.boot)
    make_figures(res, a.figures)
