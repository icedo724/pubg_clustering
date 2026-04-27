import logging
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler

import config

logger = logging.getLogger(__name__)

# PUBG API 원본 컬럼 → 내부 피처명 매핑
_RENAME = {
    "kills": "kills",
    "assists": "assists",
    "losses": "deaths",        # PUBG API: losses = 패배 라운드 수 (deaths 대용)
    "wins": "wins",
    "top10s": "top10s",
    "roundsPlayed": "rounds_played",
    "damageDealt": "damage_dealt",
    "headshotKills": "headshot_kills",
    "timeSurvived": "time_survived",  # 단위: 초
}


class Preprocessor:
    """원시 스탯 DataFrame → 정규화된 피처 DataFrame."""

    def __init__(self):
        self.scaler = StandardScaler()

    # ─── private ────────────────────────────────────────────────────────────

    def _rename_cols(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.rename(columns=_RENAME)

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        n = df["rounds_played"].replace(0, np.nan)

        df["kills_per_game"] = df["kills"] / n
        df["damage_per_game"] = df["damage_dealt"] / n
        df["survival_time_per_game"] = df["time_survived"] / n / 60   # 분 단위

        df["win_rate"] = df["wins"] / n
        df["top10_rate"] = df["top10s"] / n
        df["headshot_rate"] = df["headshot_kills"] / df["kills"].replace(0, np.nan)

        # KDA: (kills + assists) / max(deaths, 1)
        df["kda"] = (df["kills"] + df["assists"]) / df["deaths"].clip(lower=1)

        return df

    def _remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """IQR 방식으로 각 피처의 극단값 행을 제거한다."""
        mask = pd.Series(True, index=df.index)
        for col in config.FEATURE_COLS:
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            mask &= df[col].between(q1 - 3 * iqr, q3 + 3 * iqr)
        removed = (~mask).sum()
        if removed:
            logger.info("이상치 제거: %d행", removed)
        return df[mask].copy()

    def _scale(self, df: pd.DataFrame) -> pd.DataFrame:
        df[config.FEATURE_COLS] = self.scaler.fit_transform(df[config.FEATURE_COLS])
        return df

    # ─── public ─────────────────────────────────────────────────────────────

    def run(self, raw_df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
        """
        전처리 파이프라인 실행.

        Returns:
            player_name, player_id, rounds_played + FEATURE_COLS (정규화됨)
        """
        df = (
            raw_df
            .pipe(self._rename_cols)
            .pipe(self._engineer_features)
        )

        # 게임모드 필터: squad 계열만 (solo/duo는 플레이스타일 자체가 달라 비교 불가)
        if "_game_mode" in df.columns:
            squad_modes = {"squad", "squad-fpp"}
            before = len(df)
            df = df[df["_game_mode"].isin(squad_modes)].copy()
            logger.info("squad 모드 필터: %d → %d명", before, len(df))

        # 최소 게임 수 필터 (통계적 신뢰성)
        min_rounds = 10
        before = len(df)
        df = df[df["rounds_played"] >= min_rounds].copy()
        logger.info("최소 %d게임 필터: %d → %d명", min_rounds, before, len(df))

        df = df.dropna(subset=config.FEATURE_COLS)
        df = self._remove_outliers(df)
        df = self._scale(df)

        keep_cols = ["player_name", "player_id", "rounds_played", "_game_mode"] + config.FEATURE_COLS
        df = df[[c for c in keep_cols if c in df.columns]].reset_index(drop=True)

        if save:
            path = Path(config.PROCESSED_DIR) / "features.csv"
            df.to_csv(path, index=False)
            logger.info("저장: %s", path)

        return df
