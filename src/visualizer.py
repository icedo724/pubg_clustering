import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from pathlib import Path
from sklearn.decomposition import PCA

import config

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

logger = logging.getLogger(__name__)

CLUSTER_COLORS = {
    "고성과 교전형": "#E74C3C",
    "저성과 교전형": "#3498DB",
    "교전회피형":    "#2ECC71",
    "입문형":        "#95A5A6",
}

FEATURE_KO = {
    "kills_per_game":           "게임당 킬",
    "damage_per_game":          "게임당 데미지",
    "survival_time_per_game":   "생존시간(분)",
    "win_rate":                 "승률",
    "top10_rate":               "탑10 비율",
    "kda":                      "KDA",
}


def _save(fig: plt.Figure, name: str):
    path = Path(config.PROCESSED_DIR) / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("저장: %s", path)


# ─── 1. 클러스터 인원 분포 ───────────────────────────────────────────────────

def plot_cluster_distribution(df: pd.DataFrame):
    counts = df["cluster_label"].value_counts().reindex(CLUSTER_COLORS.keys()).dropna()
    colors = [CLUSTER_COLORS[l] for l in counts.index]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # 막대그래프
    bars = ax1.bar(counts.index, counts.values, color=colors, edgecolor="white", linewidth=1.5)
    ax1.set_title("클러스터별 플레이어 수", fontsize=14, fontweight="bold")
    ax1.set_ylabel("플레이어 수")
    ax1.tick_params(axis="x", rotation=15)
    for bar, val in zip(bars, counts.values):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                 f"{val:,}명", ha="center", va="bottom", fontsize=10)

    # 파이차트
    wedges, texts, autotexts = ax2.pie(
        counts.values,
        labels=counts.index,
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        pctdistance=0.75,
    )
    for t in autotexts:
        t.set_fontsize(10)
    ax2.set_title("클러스터 비율", fontsize=14, fontweight="bold")

    fig.suptitle(f"PUBG 플레이어 클러스터 분포  (n={len(df):,}명)", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save(fig, "01_cluster_distribution.png")


# ─── 2. 레이더 차트 ─────────────────────────────────────────────────────────

def plot_radar(df: pd.DataFrame):
    features = config.FEATURE_COLS
    labels = [FEATURE_KO[f] for f in features]
    n = len(features)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]  # 닫기

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    cluster_means = df.groupby("cluster_label")[features].mean()

    # 0~1 정규화 (레이더 표시용)
    mins = cluster_means.min()
    maxs = cluster_means.max()
    norm = (cluster_means - mins) / (maxs - mins + 1e-9)

    for label, row in norm.iterrows():
        values = row.tolist() + row.tolist()[:1]
        color = CLUSTER_COLORS.get(label, "gray")
        ax.plot(angles, values, "o-", linewidth=2, color=color, label=label)
        ax.fill(angles, values, alpha=0.12, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=8)
    ax.set_title("클러스터별 플레이 스타일 프로파일", fontsize=14, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=10)

    plt.tight_layout()
    _save(fig, "02_cluster_radar.png")


# ─── 3. PCA 2D 산점도 ────────────────────────────────────────────────────────

def plot_pca_scatter(df: pd.DataFrame):
    X = df[config.FEATURE_COLS].values
    pca2 = PCA(n_components=2, random_state=config.RANDOM_STATE)
    coords = pca2.fit_transform(X)

    fig, ax = plt.subplots(figsize=(10, 7))

    for label, color in CLUSTER_COLORS.items():
        mask = df["cluster_label"] == label
        if mask.sum() == 0:
            continue
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=color, label=label, alpha=0.4, s=15, linewidths=0,
        )
        # 중심점
        cx, cy = coords[mask, 0].mean(), coords[mask, 1].mean()
        ax.scatter(cx, cy, c=color, s=200, marker="*", edgecolors="black", linewidths=0.8, zorder=5)

    ev = pca2.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}% 설명)", fontsize=12)
    ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}% 설명)", fontsize=12)
    ax.set_title("PCA 2D 플레이어 분포 (★ = 클러스터 중심)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _save(fig, "03_pca_scatter.png")


# ─── 4. A/B 테스트 결과 ──────────────────────────────────────────────────────

def plot_ab_results(result_csv: str = "ab_result_exp_01.csv"):
    path = Path(config.PROCESSED_DIR) / result_csv
    if not path.exists():
        logger.warning("A/B 결과 파일 없음: %s", path)
        return

    res = pd.read_csv(path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    labels = res["cluster_label"].tolist()
    x = np.arange(len(labels))
    width = 0.35
    colors_a = "#AED6F1"
    colors_b = [CLUSTER_COLORS.get(l, "gray") for l in labels]

    # 그룹별 평균 비교
    bars_a = ax1.bar(x - width / 2, res["mean_A"], width, label="A (Control)", color=colors_a, edgecolor="white")
    bars_b = ax1.bar(x + width / 2, res["mean_B"], width, label="B (Treatment)", color=colors_b, edgecolor="white")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, fontsize=10)
    ax1.set_title("그룹별 세그먼트 KPI 평균 비교", fontsize=13, fontweight="bold")
    ax1.set_ylabel("KPI 지표값 (표준화)")
    ax1.legend()
    ax1.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)

    # p-value 및 유의성 표시
    for i, row in res.iterrows():
        y_max = max(row["mean_A"], row["mean_B"]) + 0.05
        sig = "***" if row["p_value"] < 0.001 else ("**" if row["p_value"] < 0.01 else ("*" if row["p_value"] < 0.05 else "ns"))
        color = "red" if row["significant"] else "gray"
        ax1.text(i, y_max, sig, ha="center", fontsize=12, color=color, fontweight="bold")

    # Cohen's d + 95% CI
    colors_d = ["#E74C3C" if s else "#BDC3C7" for s in res["significant"]]
    ax2.barh(labels, res["effect_size"], color=colors_d, edgecolor="white")
    ax2.errorbar(
        res["effect_size"], labels,
        xerr=[res["effect_size"] - res["ci_95_low"], res["ci_95_high"] - res["effect_size"]],
        fmt="none", color="black", capsize=4, linewidth=1.5,
    )
    ax2.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax2.axvline(0.2, color="orange", linewidth=1, linestyle=":", alpha=0.7, label="소효과 (d=0.2)")
    ax2.set_title("효과 크기 (Cohen's d) & 95% CI", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Cohen's d")
    ax2.legend(fontsize=9)

    sig_patch = mpatches.Patch(color="#E74C3C", label="p < 0.05 (유의)")
    ns_patch  = mpatches.Patch(color="#BDC3C7", label="p ≥ 0.05 (비유의)")
    ax2.legend(handles=[sig_patch, ns_patch], fontsize=9, loc="lower right")

    fig.suptitle("A/B 테스트: 클러스터별 맞춤 콘텐츠 추천 효과", fontsize=15, fontweight="bold")
    plt.tight_layout()
    _save(fig, "04_ab_results.png")


# ─── 5. 요인 중요도 (클러스터 간 분산) ──────────────────────────────────────

def plot_feature_importance(df: pd.DataFrame):
    """클러스터 간 분산이 클수록 클러스터링에 기여한 요인."""
    between_var = df.groupby("cluster_label")[config.FEATURE_COLS].mean().var()
    between_var = between_var.sort_values(ascending=True)
    labels_ko = [FEATURE_KO[f] for f in between_var.index]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#E74C3C" if v == between_var.max() else "#3498DB" for v in between_var.values]
    ax.barh(labels_ko, between_var.values, color=colors, edgecolor="white")
    ax.set_title("클러스터 판별에 기여한 요인\n(클러스터 간 분산 기준)", fontsize=13, fontweight="bold")
    ax.set_xlabel("클러스터 간 분산")
    ax.axvline(between_var.mean(), color="gray", linestyle="--", alpha=0.6, label="평균")
    ax.legend()

    plt.tight_layout()
    _save(fig, "05_feature_importance.png")


# ─── entry ───────────────────────────────────────────────────────────────────

def run_all(df: pd.DataFrame, ab_result_csv: str = "ab_result_exp_01.csv"):
    logger.info("시각화 생성 중...")
    plot_cluster_distribution(df)
    plot_radar(df)
    plot_pca_scatter(df)
    plot_ab_results(ab_result_csv)
    plot_feature_importance(df)
    logger.info("시각화 완료 (5개 저장)")
