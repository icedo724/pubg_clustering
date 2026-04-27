"""
PUBG A/B 테스트 프레임워크.

설계:
  - 클러스터 내 층화 무작위 배정 (stratified 50:50)
  - 세그먼트별 적합 지표로 독립 검정 (per-cluster KPI)
  - 연속형 지표: Welch t-test
  - 효과 크기: Cohen's d  /  다중 비교: Bonferroni 보정

검정력 분석:
  - 실제 클러스터 인원 기반 MDE (최소 검출 효과 크기) 계산
  - α_adj = 0.05 / 4 = 0.0125  /  1-β = 0.80 기준

사용법:
  tester = ABTester()
  df = tester.assign_groups(clustered_df)
  power_df = tester.power_analysis(df)   # 배포 전 설계 검토
  report = tester.run(df)                # 실제 실험 데이터로 검정
"""
import logging
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from scipy import stats
from scipy.stats import norm
from pathlib import Path

import config

logger = logging.getLogger(__name__)

# 세그먼트별 평가 지표 — 행동 패턴에 부합하는 KPI 선택 (설계 결정)
CLUSTER_METRICS: dict[str, str] = {
    "고성과 교전형":  "kda",                      # 전투 성과 핵심 지표
    "저성과 교전형":  "survival_time_per_game",    # 팀플레이 개선 → 생존시간 증가
    "교전회피형":     "top10_rate",                # 생존 전략 강화 → 탑10 비율
    "입문형":         "kda",                       # 기초 숙련도 → KDA
}


@dataclass
class TestResult:
    cluster: int
    cluster_label: str
    metric: str               # 검정에 사용된 지표
    n_a: int
    n_b: int
    mean_a: float
    mean_b: float
    lift_pct: float           # (B - A) / |A| × 100
    p_value: float
    p_value_adj: float        # Bonferroni 보정 p-value
    effect_size: float        # Cohen's d
    significant: bool
    ci_95: tuple[float, float]


@dataclass
class ABReport:
    experiment_name: str
    results: list[TestResult] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        rows = [
            {
                "cluster":        r.cluster,
                "cluster_label":  r.cluster_label,
                "metric":         r.metric,
                "n_A":            r.n_a,
                "n_B":            r.n_b,
                "mean_A":         round(r.mean_a, 4),
                "mean_B":         round(r.mean_b, 4),
                "lift_pct":       round(r.lift_pct, 2),
                "p_value":        round(r.p_value, 4),
                "p_value_adj":    round(r.p_value_adj, 4),
                "effect_size":    round(r.effect_size, 4),
                "significant":    r.significant,
                "ci_95_low":      round(r.ci_95[0], 4),
                "ci_95_high":     round(r.ci_95[1], 4),
            }
            for r in self.results
        ]
        return pd.DataFrame(rows)

    def summary(self) -> str:
        df = self.to_dataframe()
        n_tests = len(df)
        lines = [
            f"\n{'='*70}",
            f"[A/B 테스트 결과]  실험: {self.experiment_name}  |  세그먼트별 KPI 사용",
            f"Bonferroni 보정: n_tests={n_tests}, α_adj={config.SIGNIFICANCE_LEVEL/n_tests:.4f}",
            f"{'='*70}",
            df.to_string(index=False),
            f"\n유의한 세그먼트: {df[df['significant']]['cluster_label'].tolist()}",
        ]
        return "\n".join(lines)


class ABTester:
    """클러스터 기반 A/B 테스터."""

    def __init__(
        self,
        split_ratio: float = config.AB_SPLIT_RATIO,
        alpha: float = config.SIGNIFICANCE_LEVEL,
        random_state: int = config.RANDOM_STATE,
    ):
        self.split_ratio = split_ratio
        self.alpha = alpha
        self.rng = np.random.default_rng(random_state)

    # ─── 그룹 배정 ──────────────────────────────────────────────────────────

    def assign_groups(self, df: pd.DataFrame) -> pd.DataFrame:
        """클러스터 내 층화 A/B 그룹 배정."""
        df = df.copy()
        df["ab_group"] = "B"
        for cluster_id in df["cluster"].unique():
            idx = df[df["cluster"] == cluster_id].index
            n_a = max(1, int(len(idx) * self.split_ratio))
            a_idx = self.rng.choice(idx, size=n_a, replace=False)
            df.loc[a_idx, "ab_group"] = "A"
        counts = df.groupby(["cluster", "ab_group"]).size().unstack(fill_value=0)
        logger.info("\nA/B 배정 현황:\n%s", counts.to_string())
        return df

    # ─── 검정력 분석 ────────────────────────────────────────────────────────

    def power_analysis(
        self, df: pd.DataFrame, beta: float = 0.20
    ) -> pd.DataFrame:
        """
        세그먼트별 최소 검출 효과 크기 (MDE) 계산.

        실제 A/B 배정 인원을 기반으로, 설계한 검정이
        어느 정도 효과 크기부터 80% 확률로 검출 가능한지 산출합니다.

        MDE = (z_α/2 + z_β) × √(1/n_A + 1/n_B)
        α_adj = SIGNIFICANCE_LEVEL / n_clusters (Bonferroni)

        Args:
            df:   ab_group 컬럼이 포함된 DataFrame
            beta: 2종 오류율 (기본 0.20 → 검정력 80%)

        Returns:
            DataFrame: 세그먼트, n_A, n_B, MDE, 비고
        """
        if "ab_group" not in df.columns:
            df = self.assign_groups(df)

        n_clusters = df["cluster"].nunique()
        alpha_adj = self.alpha / n_clusters
        z_alpha = norm.ppf(1 - alpha_adj / 2)
        z_beta  = norm.ppf(1 - beta)

        rows = []
        for cluster_id in sorted(df["cluster"].unique()):
            cluster_df = df[df["cluster"] == cluster_id]
            label = cluster_df["cluster_label"].iloc[0]
            n_a = int((cluster_df["ab_group"] == "A").sum())
            n_b = int((cluster_df["ab_group"] == "B").sum())
            mde = (z_alpha + z_beta) * np.sqrt(1 / n_a + 1 / n_b)
            metric = CLUSTER_METRICS.get(label, "kda")
            rows.append({
                "세그먼트":           label,
                "평가 지표":          metric,
                "n_A":               n_a,
                "n_B":               n_b,
                "MDE (Cohen's d)":   round(mde, 3),
                "비고":              f"d≥{mde:.3f}부터 80% 확률 검출",
            })

        result_df = pd.DataFrame(rows)
        logger.info(
            "\n[검정력 분석]  α_adj=%.4f  1-β=%.0f%%\n%s",
            alpha_adj, (1 - beta) * 100, result_df.to_string(index=False),
        )
        path = Path(config.PROCESSED_DIR) / "power_analysis.csv"
        result_df.to_csv(path, index=False, encoding="utf-8-sig")
        logger.info("저장: %s", path)
        return result_df

    # ─── 통계 검정 ──────────────────────────────────────────────────────────

    def _welch_t_test(
        self, a_vals: np.ndarray, b_vals: np.ndarray
    ) -> tuple[float, float, tuple[float, float]]:
        """Welch t-test → (p_value, Cohen's d, 95% CI)."""
        _, p = stats.ttest_ind(a_vals, b_vals, equal_var=False)
        pooled_std = np.sqrt((a_vals.std() ** 2 + b_vals.std() ** 2) / 2)
        cohen_d = (b_vals.mean() - a_vals.mean()) / (pooled_std + 1e-9)
        diff = b_vals.mean() - a_vals.mean()
        se = np.sqrt(a_vals.var() / len(a_vals) + b_vals.var() / len(b_vals))
        ci = (diff - 1.96 * se, diff + 1.96 * se)
        return float(p), float(cohen_d), ci

    # ─── 실행 ───────────────────────────────────────────────────────────────

    def run(
        self,
        df: pd.DataFrame,
        experiment_name: str = "exp_01",
        use_cluster_metrics: bool = True,
        fallback_metric: str = "kda",
    ) -> ABReport:
        """
        A/B 테스트 실행.

        Args:
            df:                   ab_group 컬럼이 포함된 DataFrame (실제 실험 결과)
            experiment_name:      실험 식별자
            use_cluster_metrics:  True면 CLUSTER_METRICS에서 세그먼트별 지표 사용
            fallback_metric:      use_cluster_metrics=False 시 단일 지표
        """
        if "ab_group" not in df.columns:
            df = self.assign_groups(df)

        report = ABReport(experiment_name=experiment_name)
        raw_results = []

        for cluster_id in sorted(df["cluster"].unique()):
            cluster_df = df[df["cluster"] == cluster_id]
            label = cluster_df["cluster_label"].iloc[0]

            target = CLUSTER_METRICS.get(label, fallback_metric) if use_cluster_metrics else fallback_metric

            if target not in df.columns:
                logger.warning("클러스터 %d (%s): 컬럼 '%s' 없음. 건너뜁니다.", cluster_id, label, target)
                continue

            a_vals = cluster_df[cluster_df["ab_group"] == "A"][target].dropna().values
            b_vals = cluster_df[cluster_df["ab_group"] == "B"][target].dropna().values

            if len(a_vals) < 2 or len(b_vals) < 2:
                logger.warning("클러스터 %d: 샘플 부족.", cluster_id)
                continue

            p, cohen_d, ci = self._welch_t_test(a_vals, b_vals)
            raw_results.append((cluster_id, label, target, a_vals, b_vals, p, cohen_d, ci))

        n_tests = len(raw_results)
        alpha_adj = self.alpha / n_tests
        logger.info("Bonferroni: α=%.4f / %d = %.4f", self.alpha, n_tests, alpha_adj)

        for cluster_id, label, target, a_vals, b_vals, p, cohen_d, ci in raw_results:
            p_adj = min(p * n_tests, 1.0)
            lift_pct = (b_vals.mean() - a_vals.mean()) / (abs(a_vals.mean()) + 1e-9) * 100
            report.results.append(
                TestResult(
                    cluster=cluster_id,
                    cluster_label=label,
                    metric=target,
                    n_a=len(a_vals),
                    n_b=len(b_vals),
                    mean_a=float(a_vals.mean()),
                    mean_b=float(b_vals.mean()),
                    lift_pct=float(lift_pct),
                    p_value=float(p),
                    p_value_adj=float(p_adj),
                    effect_size=float(cohen_d),
                    significant=p_adj < self.alpha,
                    ci_95=ci,
                )
            )

        result_df = report.to_dataframe()
        path = Path(config.PROCESSED_DIR) / f"ab_result_{experiment_name}.csv"
        result_df.to_csv(path, index=False)
        logger.info("저장: %s", path)
        return report
