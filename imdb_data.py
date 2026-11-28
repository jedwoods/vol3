"""Download and clean the IMDb non-commercial datasets.

Source: https://datasets.imdbws.com/
Documentation: https://developer.imdb.com/non-commercial-datasets/

Information courtesy of IMDb (https://www.imdb.com). Used with permission.
These files are for personal, non-commercial use. They are gitignored and
must not be pushed to GitHub.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_PATH = ROOT / "data" / "processed" / "movies.csv.gz"
BASE_URL = "https://datasets.imdbws.com"

DATASETS = (
    "title.basics.tsv.gz",
    "title.ratings.tsv.gz",
    "title.crew.tsv.gz",
    "title.episode.tsv.gz",
    "title.principals.tsv.gz",
    "title.akas.tsv.gz",
    "name.basics.tsv.gz",
)

# Supervised table: feature films with a rating that is not a handful of votes.
TITLE_TYPES = ("movie",)
MIN_VOTES = 100
MIN_YEAR = 1910
MAX_YEAR = 2026
MIN_RUNTIME = 40
MAX_RUNTIME = 300
# Drop genre indicators that appear on only a handful of films.
MIN_GENRE_FILMS = 100

BASICS_COLUMNS = [
    "tconst",
    "titleType",
    "primaryTitle",
    "isAdult",
    "startYear",
    "runtimeMinutes",
    "genres",
]


def download(datasets: tuple[str, ...] = DATASETS) -> None:
    """Download any missing dumps. Uses curl because this machine's Python
    certificates fail verification against datasets.imdbws.com."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in datasets:
        dest = RAW_DIR / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"already present  {name}")
            continue
        print(f"downloading      {name}")
        subprocess.run(
            [
                "curl",
                "-L",
                "--fail",
                "--retry",
                "3",
                "--retry-delay",
                "2",
                "-o",
                str(dest),
                f"{BASE_URL}/{name}",
            ],
            check=True,
        )


def _read_basics() -> pd.DataFrame:
    return pd.read_csv(
        RAW_DIR / "title.basics.tsv.gz",
        sep="\t",
        na_values="\\N",
        usecols=BASICS_COLUMNS,
        dtype="string",
        low_memory=False,
    )


def _read_ratings() -> pd.DataFrame:
    return pd.read_csv(
        RAW_DIR / "title.ratings.tsv.gz",
        sep="\t",
        na_values="\\N",
        usecols=["tconst", "averageRating", "numVotes"],
        dtype={"tconst": "string"},
        low_memory=False,
    )


def clean_movies(
    title_types: tuple[str, ...] = TITLE_TYPES,
    min_votes: int = MIN_VOTES,
    min_year: int = MIN_YEAR,
    max_year: int = MAX_YEAR,
    min_runtime: int = MIN_RUNTIME,
    max_runtime: int = MAX_RUNTIME,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the modeling table and a row-count report for each filter.

    numVotes is a filter, not a feature. A new movie does not have a vote
    count yet, so using it to predict the rating would leak popularity.
    """
    basics = _read_basics()
    ratings = _read_ratings()
    ratings["averageRating"] = pd.to_numeric(ratings["averageRating"], errors="coerce")
    ratings["numVotes"] = pd.to_numeric(ratings["numVotes"], errors="coerce")

    steps: list[tuple[str, int]] = [("title.basics rows", len(basics))]
    frame = basics[basics["titleType"].isin(title_types)].copy()
    steps.append((f"titleType in {list(title_types)}", len(frame)))

    frame["isAdult"] = pd.to_numeric(frame["isAdult"], errors="coerce")
    frame = frame[frame["isAdult"].eq(0)].copy()
    steps.append(("non-adult", len(frame)))

    frame = frame.merge(ratings, on="tconst", how="inner")
    steps.append(("has an IMDb rating", len(frame)))

    frame["startYear"] = pd.to_numeric(frame["startYear"], errors="coerce")
    frame["runtimeMinutes"] = pd.to_numeric(frame["runtimeMinutes"], errors="coerce")

    filters = [
        ("start year present", frame["startYear"].notna()),
        (f"year {min_year}–{max_year}", frame["startYear"].between(min_year, max_year)),
        ("runtime present", frame["runtimeMinutes"].notna()),
        (
            f"runtime {min_runtime}–{max_runtime} min",
            frame["runtimeMinutes"].between(min_runtime, max_runtime),
        ),
        ("genres present", frame["genres"].notna() & frame["genres"].str.len().gt(0)),
        ("rating present", frame["averageRating"].notna()),
        (f"at least {min_votes} votes", frame["numVotes"].ge(min_votes)),
    ]
    mask = pd.Series(True, index=frame.index)
    for label, step in filters:
        mask = mask & step.fillna(False)
        steps.append((label, int(mask.sum())))

    clean = frame.loc[mask, [
        "tconst",
        "primaryTitle",
        "titleType",
        "startYear",
        "runtimeMinutes",
        "genres",
        "averageRating",
        "numVotes",
    ]].copy()
    clean["startYear"] = clean["startYear"].astype(int)
    clean["runtimeMinutes"] = clean["runtimeMinutes"].astype(int)
    clean["numVotes"] = clean["numVotes"].astype(int)
    clean = clean.sort_values("tconst").reset_index(drop=True)

    report = pd.DataFrame(steps, columns=["step", "rows_remaining"])
    report["rows_removed"] = report["rows_remaining"].shift(1) - report["rows_remaining"]
    report.loc[0, "rows_removed"] = 0
    report["rows_removed"] = report["rows_removed"].astype(int)
    return clean, report


def save_movies(movies: pd.DataFrame, path: Path = PROCESSED_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    movies.to_csv(path, index=False)
    return path


def feature_matrix(
    movies: pd.DataFrame,
    min_genre_films: int = MIN_GENRE_FILMS,
) -> tuple[pd.DataFrame, pd.Series]:
    """Year, runtime, and one column per genre. Genres stay multi-hot.

    A film can carry up to three genres. Indicators seen on fewer than
    min_genre_films rows are dropped so a tag like Talk-Show, which shows
    up on a few films, cannot dominate a split.
    """
    genres = movies["genres"].str.get_dummies(sep=",")
    genres = genres.loc[:, genres.sum() >= min_genre_films]
    features = pd.concat(
        [
            movies[["startYear", "runtimeMinutes"]].reset_index(drop=True),
            genres.reset_index(drop=True),
        ],
        axis=1,
    )
    target = movies["averageRating"].reset_index(drop=True)
    target.name = "averageRating"
    return features, target


if __name__ == "__main__":
    download()
    movies, report = clean_movies()
    out = save_movies(movies)
    print(report.to_string(index=False))
    print(f"wrote {len(movies):,} rows to {out}")
