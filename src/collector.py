import time
import logging
import requests
import pandas as pd
from pathlib import Path
from typing import Optional

import config

logger = logging.getLogger(__name__)

class PUBGCollector:
    """PUBG API에서 플레이어 시즌 스탯을 수집한다."""

    def __init__(self, shard: str = config.DEFAULT_SHARD):
        if not config.API_KEY:
            raise EnvironmentError(
                "PUBG_API_KEY 환경변수가 설정되지 않았습니다.\n"
                ".env.example 을 참고해 프로젝트 루트에 .env 파일을 만드세요:\n"
                "  PUBG_API_KEY=your_api_key_here"
            )
        self.headers = {
            "Authorization": f"Bearer {config.API_KEY}",
            "Accept": "application/vnd.api+json",
        }
        self.shard = shard
        self.base = f"{config.BASE_URL}/{shard}"

    # ─── low-level ──────────────────────────────────────────────────────────

    def _get(self, endpoint: str) -> dict:
        url = f"{self.base}/{endpoint}"
        resp = requests.get(url, headers=self.headers)
        resp.raise_for_status()
        time.sleep(config.REQUEST_DELAY)   # rate limit 준수
        return resp.json()

    # ─── public ─────────────────────────────────────────────────────────────

    def fetch_current_season(self) -> str:
        """현재 시즌 ID를 반환한다."""
        data = self._get("seasons")
        for season in data["data"]:
            if season["attributes"]["isCurrentSeason"]:
                return season["id"]
        raise RuntimeError("현재 시즌을 찾을 수 없습니다.")

    def fetch_player_ids(self, player_names: list[str]) -> dict[str, str]:
        """플레이어 이름 → accountId 매핑을 반환한다."""
        names_param = ",".join(player_names)
        data = self._get(f"players?filter[playerNames]={names_param}")
        return {p["attributes"]["name"]: p["id"] for p in data["data"]}

    def fetch_season_stats(
        self, player_id: str, season_id: str, game_mode: str = "squad-fpp"
    ) -> Optional[dict]:
        """
        단일 플레이어의 시즌 스탯 딕셔너리를 반환한다.
        game_mode="auto"면 roundsPlayed가 가장 많은 모드를 자동 선택한다.
        """
        try:
            data = self._get(f"players/{player_id}/seasons/{season_id}")
        except requests.HTTPError as e:
            logger.warning("stats fetch 실패 (%s): %s", player_id, e)
            return None

        all_modes: dict = data["data"]["attributes"].get("gameModeStats", {})

        if game_mode == "auto":
            if not all_modes:
                return None
            # roundsPlayed 최대인 모드 선택
            best_mode = max(all_modes, key=lambda m: all_modes[m].get("roundsPlayed", 0))
            stats = all_modes[best_mode]
            if stats.get("roundsPlayed", 0) == 0:
                return None
            stats["_game_mode"] = best_mode
            return stats

        return all_modes.get(game_mode)

    def fetch_sample_match_ids(self, n_matches: int = 10) -> list[str]:
        """
        /samples 엔드포인트로 최근 매치 ID를 랜덤 샘플링한다.
        반환값은 최대 n_matches개의 매치 ID 리스트.
        """
        data = self._get("samples")
        match_ids = [
            rel["id"]
            for rel in data["data"]["relationships"]["matches"]["data"]
        ]
        sampled = match_ids[:n_matches]
        logger.info("샘플 매치 %d개 확보 (전체 %d개 중)", len(sampled), len(match_ids))
        return sampled

    def fetch_player_ids_from_match(self, match_id: str) -> list[str]:
        """매치 데이터에서 참가자 account ID 목록을 추출한다."""
        try:
            data = self._get(f"matches/{match_id}")
        except requests.HTTPError as e:
            logger.warning("매치 fetch 실패 (%s): %s", match_id, e)
            return []

        participants = [
            item for item in data.get("included", [])
            if item["type"] == "participant"
        ]
        player_ids = [
            p["attributes"]["stats"]["playerId"]
            for p in participants
            if p["attributes"]["stats"].get("playerId", "").startswith("account.")  # 봇(ai.*) 제외
        ]
        return player_ids

    # ─── pipeline entry ─────────────────────────────────────────────────────

    def collect(
        self,
        player_names: list[str],
        season_id: Optional[str] = None,
        game_mode: str = "squad-fpp",
        save: bool = True,
    ) -> pd.DataFrame:
        """
        플레이어 목록의 시즌 스탯을 수집하여 DataFrame으로 반환한다.

        Args:
            player_names: PUBG 닉네임 목록
            season_id:    None이면 현재 시즌 자동 조회
            game_mode:    squad-fpp | squad | solo-fpp | solo …
            save:         True면 data/raw/ 에 CSV 저장
        """
        if season_id is None:
            season_id = self.fetch_current_season()
            logger.info("현재 시즌: %s", season_id)

        id_map = self.fetch_player_ids(player_names)
        rows = []

        for name, pid in id_map.items():
            stats = self.fetch_season_stats(pid, season_id, game_mode)
            if stats is None:
                continue
            row = {"player_name": name, "player_id": pid, "season": season_id}
            row.update(stats)
            rows.append(row)
            logger.info("수집 완료: %s", name)

        df = pd.DataFrame(rows)

        if save and not df.empty:
            path = Path(config.RAW_DIR) / f"{season_id}_{game_mode}.csv"
            df.to_csv(path, index=False)
            logger.info("저장: %s", path)

        return df

    def collect_from_samples(
        self,
        n_matches: int = 1012,
        max_players: int = 10000,
        season_id: Optional[str] = None,
        game_mode: str = "auto",
        checkpoint_every: int = 100,
    ) -> pd.DataFrame:
        """
        /samples → 매치 → 플레이어 ID → 시즌 스탯 순으로 모집단 샘플링.
        중단/재시작을 위한 체크포인트를 checkpoint_every명마다 저장한다.

        Args:
            n_matches:        샘플링할 매치 수 (최대 ~1012개/day)
            max_players:      수집할 최대 플레이어 수
            season_id:        None이면 현재 시즌 자동 조회
            game_mode:        squad-fpp | squad | auto(최다 플레이 모드)
            checkpoint_every: N명마다 중간 저장
        """
        if season_id is None:
            season_id = self.fetch_current_season()
            logger.info("현재 시즌: %s", season_id)

        checkpoint_path = Path(config.RAW_DIR) / f"sampled_{season_id}_{game_mode}.csv"
        done_ids: set[str] = set()

        # 이전 체크포인트 로드 (재시작 지원)
        if checkpoint_path.exists():
            prev = pd.read_csv(checkpoint_path)
            done_ids = set(prev["player_id"].tolist())
            logger.info("체크포인트 로드: 이미 %d명 수집됨, 이어서 진행", len(done_ids))
            rows = prev.to_dict("records")
        else:
            rows = []

        # 1. 매치 ID 수집 → 플레이어 ID 추출
        match_ids = self.fetch_sample_match_ids(n_matches)

        all_player_ids: list[str] = []
        seen: set[str] = set()
        for i, mid in enumerate(match_ids, 1):
            ids = self.fetch_player_ids_from_match(mid)
            new_ids = [pid for pid in ids if pid not in seen and pid not in done_ids]
            seen.update(new_ids)
            all_player_ids.extend(new_ids)
            logger.info("[매치 %d/%d] +%d명 (누적 미수집 %d명)", i, len(match_ids), len(new_ids), len(all_player_ids))
            if len(all_player_ids) + len(done_ids) >= max_players:
                break

        remaining = max_players - len(done_ids)
        target_ids = all_player_ids[:remaining]
        eta_min = len(target_ids) * config.REQUEST_DELAY / 60
        logger.info("수집 대상: %d명 | 예상 소요: %.0f분 (%.1f시간)", len(target_ids), eta_min, eta_min / 60)

        # 2. 시즌 스탯 수집 (체크포인트 포함)
        for i, pid in enumerate(target_ids, 1):
            stats = self.fetch_season_stats(pid, season_id, game_mode)
            if stats is None:
                continue
            row = {"player_id": pid, "season": season_id}
            row.update(stats)
            rows.append(row)

            if i % checkpoint_every == 0 or i == len(target_ids):
                df_ckpt = pd.DataFrame(rows)
                df_ckpt.to_csv(checkpoint_path, index=False)
                total = len(done_ids) + i
                logger.info("[체크포인트] %d/%d명 완료 (%.1f%%) → 저장", total, max_players, total / max_players * 100)

        df = pd.DataFrame(rows)
        logger.info("최종 저장: %s (%d명)", checkpoint_path, len(df))
        return df
