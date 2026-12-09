"""The shared full feature set: base features plus director, writer, and cast track records.

Every full-feature model (OLS selection, model comparison, out-of-bag importance,
the paper's tables) builds its columns here so they all use the same 31 columns
on the same split.

Groups, in the order `ols_selection.ipynb` tests them:

    Year, Runtime, Genres                  base features from `imdb_data.feature_matrix`
    Director / Writer / Cast track record  shrunk mean rating of earlier films, plus film count

Every feature uses only information available before the film's release.
Track records use training ratings only, and only from each person's films
released in strictly earlier years (`people_features.prior_track_record`).
Ratings come from the current snapshot, so an earlier film's rating is today's
average, not the one on the later film's release date.

Dropped on 9 Dec 2026 (kept out so every feature is clearly about the film or
its makers and known at release): squared year and runtime, director career
(age, age-missing flag, prior films, director wrote, writer count), cast size
(tracks how completely IMDb lists credits), and the retitled flag (mostly marks
foreign films that later found international distribution).
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

import people_features as pf
from imdb_data import PROCESSED_PATH, clean_movies, download, feature_matrix, save_movies

SEED = 42
TEST_SIZE = 0.2
SHRINK = 5
PEOPLE_DUMPS = ("title.crew.tsv.gz", "title.principals.tsv.gz", "name.basics.tsv.gz")
NUMERIC = ["startYear", "runtimeMinutes"]


def load_movies(path=PROCESSED_PATH) -> pd.DataFrame:
    """The cleaned movie table. Builds and caches it if missing."""
    if path.exists():
        return pd.read_csv(path, dtype={"tconst": "string", "genres": "string"})
    download(("title.basics.tsv.gz", "title.ratings.tsv.gz"))
    movies, _ = clean_movies()
    save_movies(movies, path)
    return movies


def split(movies: pd.DataFrame):
    """Base features and the shared 80/20 split (seed 42)."""
    X, y = feature_matrix(movies)
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED)


def groups(genre_cols) -> dict[str, list[str]]:
    return {
        "Year": ["startYear"],
        "Runtime": ["runtimeMinutes"],
        "Genres": list(genre_cols),
        "Director track record": ["director_score", "director_films"],
        "Writer track record": ["writer_score", "writer_films"],
        "Cast track record": ["cast_score", "cast_films"],
    }


def build(movies: pd.DataFrame, X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Full feature frames for the split, plus the group map.

    Returns F_train, F_test (indexed like X_train, X_test, columns in group
    order) and the dict of groups to column names. Reading the people dumps
    takes about a minute.
    """
    download(PEOPLE_DUMPS)
    directors = pf.read_crew(movies["tconst"], "directors")
    writers = pf.read_crew(movies["tconst"], "writers")
    cast = pf.read_cast(movies["tconst"])

    rating = movies.set_index("tconst")["averageRating"]
    ids = movies["tconst"]
    train_ids, test_ids = ids.loc[X_train.index], ids.loc[X_test.index]

    year = movies.set_index("tconst")["startYear"]
    all_ids = pd.Index(train_ids).append(pd.Index(test_ids))
    train_parts, test_parts = [], []
    for prefix, pairs in [("director", directors), ("writer", writers), ("cast", cast)]:
        scores = pf.prior_track_record(pairs, rating, year, train_ids, all_ids, prefix,
                                       shrink=SHRINK)
        train_parts.append(scores.loc[train_ids])
        test_parts.append(scores.loc[test_ids])

    F_train = pd.concat(
        [X_train, pd.concat(train_parts, axis=1).loc[train_ids].set_axis(X_train.index)], axis=1)
    F_test = pd.concat(
        [X_test, pd.concat(test_parts, axis=1).loc[test_ids].set_axis(X_test.index)], axis=1)

    genre_cols = [c for c in X_train.columns if c not in NUMERIC]
    group_map = groups(genre_cols)
    columns = [c for cols in group_map.values() for c in cols]
    assert set(columns) == set(F_train.columns), set(columns) ^ set(F_train.columns)
    F_train, F_test = F_train[columns], F_test[columns]
    assert not F_train.isna().any().any() and not F_test.isna().any().any()
    return F_train, F_test, group_map
