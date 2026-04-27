"""
PUBG 플레이어 클러스터링.

파이프라인: PCA(분산 90% 기준) → K-Means
보조 분석:  compare_gmm() 으로 K-Means vs GMM 비교 (BIC, AIC, Silhouette)
"""
import json
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

import config

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

logger = logging.getLogger(__name__)


class Clusterer:
    """PCA → K-Means 기반 플레이어 유형 분류."""

    def __init__(self, n_clusters: int = config.N_CLUSTERS, random_state: int = config.RANDOM_STATE):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.pca: PCA | None = None
        self.model: KMeans | None = None
        self.silhouette: float | None = None

    # ─── PCA ────────────────────────────────────────────────────────────────

    def _apply_pca(self, X: np.ndarray, variance_threshold: float = 0.90) -> np.ndarray:
        pca_full = PCA(random_state=self.random_state)
        pca_full.fit(X)
        cumvar = np.cumsum(pca_full.explained_variance_ratio_)
        n_components = int(np.searchsorted(cumvar, variance_threshold) + 1)
        logger.info(
            "PCA: %d개 피처 → %d개 주성분 (누적 설명분산 %.1f%%)",
            X.shape[1], n_components, cumvar[n_components - 1] * 100,
        )
        self._plot_pca_variance(pca_full.explained_variance_ratio_, cumvar, n_components)
        self.pca = PCA(n_components=n_components, random_state=self.random_state)
        return self.pca.fit_transform(X)

    def _plot_pca_variance(self, evr, cumvar, n_components):
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(range(1, len(evr) + 1), evr * 100, alpha=0.6, label="개별 설명분산")
        ax.plot(range(1, len(cumvar) + 1), cumvar * 100, "ro-", label="누적 설명분산")
        ax.axvline(n_components, color="green", linestyle="--", alpha=0.7, label=f"선택 PC={n_components}")
        ax.axhline(90, color="gray", linestyle=":", alpha=0.5, label="90% 기준선")
        ax.set(xlabel="주성분 번호", ylabel="설명분산 (%)", title="PCA 설명분산")
        ax.legend()
        plt.tight_layout()
        path = Path(config.PROCESSED_DIR) / "pca_variance.png"
        plt.savefig(path, dpi=120)
        plt.close()
        logger.info("저장: %s", path)

    # ─── Elbow / Silhouette ──────────────────────────────────────────────────

    def find_optimal_k(self, X: np.ndarray, k_range: range = range(2, 11)) -> int:
        inertias, sils = [], []
        for k in k_range:
            km = KMeans(n_clusters=k, random_state=self.random_state, n_init="auto")
            labels = km.fit_predict(X)
            inertias.append(km.inertia_)
            sils.append(silhouette_score(X, labels))
        best_k = k_range[int(np.argmax(sils))]
        logger.info("최적 K: %d (silhouette=%.4f)", best_k, max(sils))
        self._plot_elbow(k_range, inertias, sils, best_k)
        return best_k

    def _plot_elbow(self, k_range, inertias, sils, best_k):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.plot(list(k_range), inertias, "bo-")
        ax1.set(xlabel="K", ylabel="Inertia", title="Elbow Method")
        ax1.axvline(best_k, color="red", linestyle="--", alpha=0.6)
        ax2.plot(list(k_range), sils, "gs-")
        ax2.set(xlabel="K", ylabel="Silhouette Score", title="Silhouette Score")
        ax2.axvline(best_k, color="red", linestyle="--", alpha=0.6, label=f"best K={best_k}")
        ax2.legend()
        plt.tight_layout()
        path = Path(config.PROCESSED_DIR) / "elbow_silhouette.png"
        plt.savefig(path, dpi=120)
        plt.close()
        logger.info("저장: %s", path)

    # ─── GMM 비교 ────────────────────────────────────────────────────────────

    def compare_gmm(
        self,
        X: np.ndarray,
        k_range: range = range(2, 7),
    ) -> pd.DataFrame:
        """
        K-Means와 GMM을 K별로 비교합니다.

        반환 컬럼: n, kmeans_silhouette, gmm_silhouette, gmm_bic, gmm_aic
        BIC/AIC가 낮을수록, Silhouette이 높을수록 좋습니다.
        """
        rows = []
        for n in k_range:
            km = KMeans(n_clusters=n, random_state=self.random_state, n_init="auto")
            km_sil = silhouette_score(X, km.fit_predict(X))

            gmm = GaussianMixture(n_components=n, random_state=self.random_state, n_init=3)
            gmm.fit(X)
            gmm_sil = silhouette_score(X, gmm.predict(X))

            rows.append({
                "n":                   n,
                "kmeans_silhouette":   round(km_sil, 4),
                "gmm_silhouette":      round(gmm_sil, 4),
                "gmm_bic":             round(gmm.bic(X), 1),
                "gmm_aic":             round(gmm.aic(X), 1),
            })

        df = pd.DataFrame(rows)
        logger.info("\nK-Means vs GMM 비교:\n%s", df.to_string(index=False))

        self._plot_gmm_comparison(df)
        path = Path(config.PROCESSED_DIR) / "gmm_comparison.csv"
        df.to_csv(path, index=False)
        logger.info("저장: %s", path)
        return df

    def _plot_gmm_comparison(self, df: pd.DataFrame):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        # Silhouette 비교
        axes[0].plot(df["n"], df["kmeans_silhouette"], "bo-", label="K-Means")
        axes[0].plot(df["n"], df["gmm_silhouette"], "rs-", label="GMM")
        axes[0].set(xlabel="K / n_components", ylabel="Silhouette Score", title="Silhouette 비교")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # GMM BIC
        axes[1].plot(df["n"], df["gmm_bic"], "g^-")
        axes[1].set(xlabel="n_components", ylabel="BIC", title="GMM BIC (낮을수록 좋음)")
        axes[1].grid(True, alpha=0.3)

        # GMM AIC
        axes[2].plot(df["n"], df["gmm_aic"], "m^-")
        axes[2].set(xlabel="n_components", ylabel="AIC", title="GMM AIC (낮을수록 좋음)")
        axes[2].grid(True, alpha=0.3)

        fig.suptitle("K-Means vs GMM 모델 비교", fontsize=14, fontweight="bold")
        plt.tight_layout()
        path = Path(config.PROCESSED_DIR) / "06_gmm_comparison.png"
        plt.savefig(path, dpi=120)
        plt.close()
        logger.info("저장: %s", path)

    # ─── 자동 레이블 결정 ────────────────────────────────────────────────────

    def _auto_label(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        클러스터 중심 특성을 읽어 4개 레이블을 자동으로 결정합니다.

        규칙:
          1. KDA + kills 합산 최고  → 고성과 교전형
          2. KDA + kills 합산 최저  → 입문형
          3. 나머지 중 survival_time 최고 → 교전회피형
          4. 나머지                 → 저성과 교전형
        """
        centers = df.groupby("cluster")[["kda", "kills_per_game", "survival_time_per_game"]].mean()
        labels: dict[int, str] = {}
        remaining = set(centers.index)

        score = centers.loc[list(remaining), ["kda", "kills_per_game"]].mean(axis=1)
        fragger = int(score.idxmax())
        labels[fragger] = "고성과 교전형"
        remaining.remove(fragger)

        score = centers.loc[list(remaining), ["kda", "kills_per_game"]].mean(axis=1)
        newbie = int(score.idxmin())
        labels[newbie] = "입문형"
        remaining.remove(newbie)

        survivor = int(centers.loc[list(remaining), "survival_time_per_game"].idxmax())
        labels[survivor] = "교전회피형"
        remaining.remove(survivor)

        labels[remaining.pop()] = "저성과 교전형"

        df["cluster_label"] = df["cluster"].map(labels)
        logger.info("자동 레이블: %s", labels)
        return df

    # ─── public ─────────────────────────────────────────────────────────────

    def fit_predict(
        self,
        feature_df: pd.DataFrame,
        auto_k: bool = False,
        use_pca: bool = True,
        variance_threshold: float = 0.90,
        run_gmm_compare: bool = False,
    ) -> pd.DataFrame:
        X = feature_df[config.FEATURE_COLS].values

        if use_pca:
            X = self._apply_pca(X, variance_threshold)

        if auto_k:
            self.n_clusters = self.find_optimal_k(X)

        if run_gmm_compare:
            self.compare_gmm(X)

        self.model = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init="auto",
        )
        raw_labels = self.model.fit_predict(X)

        self.silhouette = float(silhouette_score(X, raw_labels))
        logger.info("Silhouette Score (K=%d): %.4f", self.n_clusters, self.silhouette)

        df = feature_df.copy()
        df["cluster"] = raw_labels

        if self.n_clusters == 4:
            df = self._auto_label(df)
        else:
            df["cluster_label"] = df["cluster"].astype(str)

        summary = df.groupby("cluster_label")[config.FEATURE_COLS].mean().round(3)
        logger.info("\n클러스터 요약:\n%s", summary.to_string())

        meta = {
            "n_clusters":    self.n_clusters,
            "silhouette":    self.silhouette,
            "pca_components": self.pca.n_components_ if self.pca else None,
            "pca_variance":   float(sum(self.pca.explained_variance_ratio_)) if self.pca else None,
        }
        (Path(config.PROCESSED_DIR) / "cluster_meta.json").write_text(json.dumps(meta, indent=2))

        path = Path(config.PROCESSED_DIR) / "clustered.csv"
        df.to_csv(path, index=False)
        logger.info("저장: %s", path)
        return df

    @property
    def centers(self) -> pd.DataFrame | None:
        if self.model is None:
            return None
        return pd.DataFrame(self.model.cluster_centers_, columns=config.FEATURE_COLS)
