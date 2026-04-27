"""
PUBG 유저 세그먼트 행동 특성 분석.

실측 클러스터 데이터만 사용합니다.
ARPU·LTV·ROI 등 외부 가정치는 포함하지 않습니다.

산출 지표:
  - 세그먼트별 피처 평균 / 표준편차 (실측)
  - 참여도 지수: 전투 지표 (KDA·킬·데미지) z-score 평균 (실측)
  - 생존 지향 지수: 생존시간·승률·탑10 z-score 평균 (실측)
  - 콘텐츠 우선순위: 규모 × |행동 편차| 기반 순위 (실측)

콘텐츠 방향 추천은 세그먼트 행동 패턴에서 논리적으로 도출하며,
처치 효과 크기·ROI는 실제 실험 데이터 없이 산출하지 않습니다.
"""
import logging
import pandas as pd
import numpy as np
from dataclasses import dataclass
from pathlib import Path

import config

logger = logging.getLogger(__name__)

# 세그먼트별 콘텐츠 방향 — 행동 특성 기반 논리적 추론
CONTENT_DIRECTION: dict[str, dict] = {
    "고성과 교전형": {
        "kpi":       "kda",
        "direction": "경쟁·성취 콘텐츠",
        "example":   "랭크 시즌 챌린지, 개인 전적 순위 노출",
        "rationale": "KDA·킬 +1.6σ: 경쟁 동기 최강, 수치 피드백에 민감",
    },
    "저성과 교전형": {
        "kpi":       "survival_time_per_game",
        "direction": "팀플레이·생존 가이드 콘텐츠",
        "example":   "팀 미션, TDM 입문 추천",
        "rationale": "교전 참여 적극적이나 생존시간 -0.54σ: 포지셔닝 개선 필요",
    },
    "교전회피형": {
        "kpi":       "top10_rate",
        "direction": "생존 전략·미션 콘텐츠",
        "example":   "생존 시간·탑10 달성 미션",
        "rationale": "생존시간 +0.79σ: 핵심 플레이 방식이 이미 생존 지향",
    },
    "입문형": {
        "kpi":       "kda",
        "direction": "온보딩·단계별 보상 콘텐츠",
        "example":   "단계별 튜토리얼 미션, 초기 보상",
        "rationale": "전 지표 -1.2σ 이하: 기초 숙련도 향상이 최우선",
    },
}

# 전투 지향 지표 (높을수록 공격적 플레이)
_COMBAT_COLS = ["kda", "kills_per_game", "damage_per_game"]
# 생존 지향 지표 (높을수록 생존 중심 플레이)
_SURVIVAL_COLS = ["survival_time_per_game", "win_rate", "top10_rate"]


@dataclass
class SegmentProfile:
    label: str
    n_users: int
    share_pct: float            # 전체 대비 비율 (%)
    combat_index: float         # 전투 지표 z-score 평균
    survival_index: float       # 생존 지표 z-score 평균
    priority_score: float       # 규모 × |행동 편차| 기반 우선순위 점수
    priority: str               # ★★★ / ★★ / ★


class SegmentProfiler:
    """세그먼트별 행동 특성을 실측 데이터로 분석합니다."""

    def __init__(self, clustered_df: pd.DataFrame):
        self.df = clustered_df
        self._results: list[SegmentProfile] | None = None

    def _priority_label(self, score: float, score_min: float, score_max: float) -> str:
        ratio = (score - score_min) / (score_max - score_min + 1e-9)
        if ratio >= 0.66:
            return "★★★"
        elif ratio >= 0.33:
            return "★★"
        else:
            return "★"

    def compute(self) -> list[SegmentProfile]:
        if self._results is not None:
            return self._results

        total = len(self.df)
        results = []

        for label in CONTENT_DIRECTION:
            mask = self.df["cluster_label"] == label
            n = mask.sum()
            if n == 0:
                continue

            seg = self.df.loc[mask, config.FEATURE_COLS]

            # 실측 z-score 평균 (이미 StandardScaler 적용된 값)
            combat_idx   = float(seg[_COMBAT_COLS].mean().mean())
            survival_idx = float(seg[_SURVIVAL_COLS].mean().mean())

            # 우선순위 점수: 규모 × 행동 편차 절댓값
            # → 크고 뚜렷한 세그먼트일수록 맞춤 콘텐츠 효과가 큼
            behavior_deviation = abs(combat_idx) + abs(survival_idx)
            priority_score = n * behavior_deviation

            results.append(SegmentProfile(
                label=label,
                n_users=int(n),
                share_pct=round(n / total * 100, 1),
                combat_index=round(combat_idx, 3),
                survival_index=round(survival_idx, 3),
                priority_score=round(priority_score, 1),
                priority="",  # 아래에서 상대 순위로 결정
            ))

        # 우선순위 레이블 상대 결정 (범위 정규화)
        score_min = min(r.priority_score for r in results)
        score_max = max(r.priority_score for r in results)
        for r in results:
            r.priority = self._priority_label(r.priority_score, score_min, score_max)

        results.sort(key=lambda r: r.priority_score, reverse=True)
        self._results = results
        return results

    def segment_stats(self) -> pd.DataFrame:
        """세그먼트별 피처 평균 (실측 표준화 값)."""
        rows = []
        for label in CONTENT_DIRECTION:
            mask = self.df["cluster_label"] == label
            if not mask.any():
                continue
            means = self.df.loc[mask, config.FEATURE_COLS].mean().round(3)
            row = {"세그먼트": label, "인원": int(mask.sum())}
            row.update(means.to_dict())
            rows.append(row)
        return pd.DataFrame(rows)

    def to_dataframe(self) -> pd.DataFrame:
        direction = CONTENT_DIRECTION
        rows = [
            {
                "세그먼트":        r.label,
                "인원":           r.n_users,
                "비율":           f"{r.share_pct}%",
                "전투 지수":      f"{r.combat_index:+.3f}σ",
                "생존 지수":      f"{r.survival_index:+.3f}σ",
                "평가 KPI":       direction[r.label]["kpi"],
                "콘텐츠 방향":    direction[r.label]["direction"],
                "우선순위":       r.priority,
            }
            for r in self.compute()
        ]
        return pd.DataFrame(rows)

    def save(self) -> pd.DataFrame:
        df = self.to_dataframe()
        path = Path(config.PROCESSED_DIR) / "segment_profile.csv"
        df.to_csv(path, index=False, encoding="utf-8-sig")
        logger.info("저장: %s", path)
        return df

    def summary_text(self) -> str:
        results = self.compute()
        lines = [
            "\n" + "=" * 65,
            "[세그먼트 행동 특성 요약]  (실측 표준화 피처 기반)",
            "=" * 65,
            f"{'우선순위':10s} {'세그먼트':14s} {'인원':>6s} {'비율':>6s} "
            f"{'전투지수':>9s} {'생존지수':>9s}",
            "-" * 65,
        ]
        for r in results:
            lines.append(
                f"{r.priority:10s} {r.label:14s} {r.n_users:>6,}명 "
                f"{r.share_pct:>5.1f}%  "
                f"{r.combat_index:>+8.3f}σ  {r.survival_index:>+8.3f}σ"
            )
        lines += [
            "=" * 65,
            "※ 지수는 StandardScaler 정규화 기준 z-score 평균입니다.",
            "※ ROI·ARPU는 실제 결제 데이터 없이 산출하지 않습니다.",
        ]
        return "\n".join(lines)
