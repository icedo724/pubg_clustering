"""
PUBG 유저 클러스터링 & A/B 테스트 파이프라인

사용법:
    python pipeline.py sample    --max-players 10000
    python pipeline.py cluster   --auto-k
    python pipeline.py abtest    --power         # 배포 전 검정력 분석
    python pipeline.py abtest                    # 실험 결과 검정 (실제 데이터 필요)
    python pipeline.py profile                   # 세그먼트 행동 특성 분석
    python pipeline.py run       --players Shroud,Ninja   # 전체 one-shot
"""
import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import config
from src.collector import PUBGCollector
from src.preprocessor import Preprocessor
from src import visualizer
from src.clusterer import Clusterer
from src.ab_test import ABTester
from src.business_model import SegmentProfiler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")


# ─── step functions ─────────────────────────────────────────────────────────

def step_collect(args) -> pd.DataFrame:
    logger.info("▶ [1/4] 데이터 수집")
    collector = PUBGCollector(shard=args.shard)
    player_names = [p.strip() for p in args.players.split(",")]
    df = collector.collect(
        player_names=player_names,
        season_id=args.season or None,
        game_mode=args.game_mode,
    )
    logger.info("수집 완료: %d명", len(df))
    return df


def step_preprocess(raw_df: pd.DataFrame) -> pd.DataFrame:
    logger.info("▶ [2/4] 전처리 & 피처 엔지니어링")
    preprocessor = Preprocessor()
    df = preprocessor.run(raw_df)
    logger.info("전처리 완료: %d명", len(df))
    return df


def step_cluster(feature_df: pd.DataFrame, args) -> pd.DataFrame:
    logger.info("▶ [3/4] 클러스터링")
    clusterer = Clusterer(n_clusters=args.n_clusters)
    df = clusterer.fit_predict(
        feature_df,
        auto_k=args.auto_k,
        use_pca=not args.no_pca,
    )
    logger.info("클러스터링 완료")
    return df


def step_abtest(clustered_df: pd.DataFrame, args) -> None:
    logger.info("▶ [4/4] A/B 테스트")
    tester = ABTester()
    df_with_groups = tester.assign_groups(clustered_df)

    if args.power:
        logger.info("검정력 분석 모드: MDE 산출 중...")
        power_df = tester.power_analysis(df_with_groups)
        print("\n[검정력 분석 결과 - 실험 배포 전 설계 검토]")
        print(power_df.to_string(index=False))
        return

    report = tester.run(
        df=df_with_groups,
        experiment_name=args.experiment_name,
        use_cluster_metrics=True,
    )
    print(report.summary())


def step_profile(clustered_df: pd.DataFrame) -> None:
    logger.info("▶ 세그먼트 행동 특성 분석")
    profiler = SegmentProfiler(clustered_df)
    profiler.save()
    print(profiler.summary_text())


# ─── load helpers ───────────────────────────────────────────────────────────

def _load_raw() -> pd.DataFrame:
    files = list(Path(config.RAW_DIR).glob("*.csv"))
    if not files:
        raise FileNotFoundError("data/raw/ 에 CSV 파일이 없습니다. sample 먼저 실행하세요.")
    latest = max(files, key=lambda p: p.stat().st_mtime)
    logger.info("로드: %s", latest.name)
    return pd.read_csv(latest)


def _load_clustered() -> pd.DataFrame:
    path = Path(config.PROCESSED_DIR) / "clustered.csv"
    if not path.exists():
        raise FileNotFoundError("clustered.csv 없음. cluster 먼저 실행하세요.")
    return pd.read_csv(path)


# ─── subcommand handlers ────────────────────────────────────────────────────

def cmd_collect(args):
    step_collect(args)


def cmd_sample(args):
    """모집단 샘플링: /samples → 매치 → 플레이어 ID → 시즌 스탯."""
    logger.info("▶ [1/4] 모집단 샘플링 수집")
    collector = PUBGCollector(shard=args.shard)
    df = collector.collect_from_samples(
        n_matches=args.n_matches,
        max_players=args.max_players,
        season_id=args.season or None,
        game_mode=args.game_mode,
        checkpoint_every=args.checkpoint_every,
    )
    logger.info("수집 완료: %d명", len(df))


def cmd_preprocess(args):
    raw_df = _load_raw()
    step_preprocess(raw_df)


def cmd_cluster(args):
    path = Path(config.PROCESSED_DIR) / "features.csv"
    if not path.exists():
        raw_df = _load_raw()
        feature_df = step_preprocess(raw_df)
    else:
        feature_df = pd.read_csv(path)
    step_cluster(feature_df, args)


def cmd_abtest(args):
    df = _load_clustered()
    step_abtest(df, args)


def cmd_profile(args):
    df = _load_clustered()
    step_profile(df)


def cmd_visualize(args):
    df = _load_clustered()
    ab_csv = f"ab_result_{args.experiment_name}.csv"
    visualizer.run_all(df, ab_csv)
    logger.info("시각화 완료")


def cmd_report(args):
    import report as rpt
    rpt.generate(ab_result_csv=f"ab_result_{args.experiment_name}.csv")
    logger.info("리포트 완료: data/processed/report.md")


def cmd_run(args):
    """전체 파이프라인 one-shot 실행."""
    raw_df = step_collect(args)
    feature_df = step_preprocess(raw_df)
    clustered_df = step_cluster(feature_df, args)
    step_abtest(clustered_df, args)
    step_profile(clustered_df)


# ─── argparse ───────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PUBG 유저 클러스터링 & A/B 테스트")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument("--shard", default=config.DEFAULT_SHARD)
        p.add_argument("--game-mode", default="squad-fpp")

    # sample
    p_sample = sub.add_parser("sample", help="/samples 엔드포인트로 모집단 랜덤 샘플링")
    p_sample.add_argument("--shard", default=config.DEFAULT_SHARD)
    p_sample.add_argument("--game-mode", default="auto", help="auto=가장 많이 플레이한 모드 자동 선택")
    p_sample.add_argument("--n-matches", type=int, default=1012, help="샘플링할 매치 수 (하루 최대 ~1012개)")
    p_sample.add_argument("--max-players", type=int, default=10000, help="최대 수집 플레이어 수")
    p_sample.add_argument("--checkpoint-every", type=int, default=100, help="N명마다 중간 저장")
    p_sample.add_argument("--season", default=None)
    p_sample.set_defaults(func=cmd_sample)

    # collect
    p_collect = sub.add_parser("collect", help="지정 플레이어 데이터 수집")
    add_common(p_collect)
    p_collect.add_argument("--players", required=True, help="닉네임 콤마 구분")
    p_collect.add_argument("--season", default=None)
    p_collect.set_defaults(func=cmd_collect)

    # preprocess
    p_pre = sub.add_parser("preprocess", help="전처리 & 피처 엔지니어링")
    p_pre.set_defaults(func=cmd_preprocess)

    # cluster
    p_cluster = sub.add_parser("cluster", help="PCA → K-Means 클러스터링")
    p_cluster.add_argument("--n-clusters", type=int, default=config.N_CLUSTERS)
    p_cluster.add_argument("--auto-k", action="store_true", help="최적 K 자동 탐색")
    p_cluster.add_argument("--no-pca", action="store_true", help="PCA 생략")
    p_cluster.set_defaults(func=cmd_cluster)

    # abtest
    p_ab = sub.add_parser("abtest", help="A/B 테스트 실행 또는 검정력 분석")
    p_ab.add_argument("--experiment-name", default="exp_01")
    p_ab.add_argument("--power", action="store_true", help="실험 배포 전 검정력 분석 (MDE 산출)")
    p_ab.set_defaults(func=cmd_abtest)

    # profile
    p_prof = sub.add_parser("profile", help="세그먼트 행동 특성 분석 (실측 데이터)")
    p_prof.set_defaults(func=cmd_profile)

    # visualize
    p_viz = sub.add_parser("visualize", help="시각화 생성")
    p_viz.add_argument("--experiment-name", default="exp_01")
    p_viz.set_defaults(func=cmd_visualize)

    # report
    p_rep = sub.add_parser("report", help="분석 리포트 생성")
    p_rep.add_argument("--experiment-name", default="exp_01")
    p_rep.set_defaults(func=cmd_report)

    # run (전체)
    p_run = sub.add_parser("run", help="전체 파이프라인 실행")
    add_common(p_run)
    p_run.add_argument("--players", required=True)
    p_run.add_argument("--season", default=None)
    p_run.add_argument("--n-clusters", type=int, default=config.N_CLUSTERS)
    p_run.add_argument("--auto-k", action="store_true")
    p_run.add_argument("--no-pca", action="store_true")
    p_run.add_argument("--experiment-name", default="exp_01")
    p_run.add_argument("--power", action="store_true", help="A/B 단계를 검정력 분석으로 대체")
    p_run.set_defaults(func=cmd_run)

    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
