"""Features built from the people on a film and its original title.

Track-record features (director, writer, lead cast) use ratings, so they are
computed from training films only. `prior_track_record` uses only each
person's films from earlier years, so a film's features hold nothing that
was unknown when it came out; `full_features.py` uses it. The older
`oof_track_record` (out-of-fold, every year) is kept for `ebm.ipynb`. The
career and title features use no ratings and can be built from every film.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from imdb_data import RAW_DIR, ROOT

CAST_CACHE = ROOT / "data" / "processed" / "cast_principals.csv.gz"
CAST_CATEGORIES = ("actor", "actress")
TOP_BILLED = 3


def read_crew(tconsts, role: str) -> pd.DataFrame:
    """One row per (film, person) for role 'directors' or 'writers', in credit order."""
    crew = pd.read_csv(
        RAW_DIR / "title.crew.tsv.gz",
        sep="\t",
        na_values="\\N",
        usecols=["tconst", role],
        dtype="string",
    )
    crew = crew[crew["tconst"].isin(set(tconsts)) & crew[role].notna()]
    pairs = crew.assign(nconst=crew[role].str.split(",")).explode("nconst")
    pairs["credit_order"] = pairs.groupby("tconst").cumcount()
    return pairs[["tconst", "nconst", "credit_order"]].reset_index(drop=True)


def read_principal_cast(tconsts, cache=CAST_CACHE) -> pd.DataFrame:
    """Every actor and actress credit in title.principals for the given films, in billing order.

    title.principals lists only a title's principal credits, about ten people
    across all roles, so this is the principal cast, not the full cast list.
    The file is about 750 MB compressed, so the result is cached in
    data/processed/. Delete the cache to rebuild it after a new download.
    """
    wanted = set(tconsts)
    if cache.exists():
        cast = pd.read_csv(cache, dtype={"tconst": "string", "nconst": "string"})
        if wanted <= set(cast["tconst"]) | _films_without_cast(cache):
            return cast[cast["tconst"].isin(wanted)].reset_index(drop=True)
    chunks = pd.read_csv(
        RAW_DIR / "title.principals.tsv.gz",
        sep="\t",
        na_values="\\N",
        usecols=["tconst", "ordering", "nconst", "category"],
        dtype={"tconst": "string", "nconst": "string", "category": "string"},
        chunksize=2_000_000,
    )
    cast = pd.concat(
        chunk[chunk["tconst"].isin(wanted) & chunk["category"].isin(CAST_CATEGORIES)]
        for chunk in chunks
    )
    cast = (
        cast.sort_values(["tconst", "ordering"])
        .assign(credit_order=lambda f: f.groupby("tconst").cumcount())
        [["tconst", "nconst", "credit_order"]]
        .reset_index(drop=True)
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    cast.to_csv(cache, index=False)
    pd.Series(sorted(wanted - set(cast["tconst"])), name="tconst").to_csv(
        _no_cast_path(cache), index=False
    )
    return cast


def read_cast(tconsts, top: int = TOP_BILLED) -> pd.DataFrame:
    """The top-billed actors and actresses of each film."""
    cast = read_principal_cast(tconsts)
    return cast[cast["credit_order"] < top].reset_index(drop=True)


def cast_size(movies, principal_cast) -> pd.DataFrame:
    """Number of actors and actresses among a film's principal credits (0 if none)."""
    counts = principal_cast.groupby("tconst").size()
    return pd.DataFrame(
        {"n_cast": counts.reindex(movies["tconst"]).fillna(0).astype(int).to_numpy()},
        index=pd.Index(movies["tconst"], name="tconst"),
    )


def _no_cast_path(cache):
    return cache.with_name(cache.name.replace(".csv.gz", "_none.csv.gz"))


def _films_without_cast(cache) -> set:
    path = _no_cast_path(cache)
    return set(pd.read_csv(path, dtype="string")["tconst"]) if path.exists() else set()


def read_people(nconsts) -> pd.DataFrame:
    """primaryName and birthYear for each nconst, from name.basics."""
    wanted = set(nconsts)
    chunks = pd.read_csv(
        RAW_DIR / "name.basics.tsv.gz",
        sep="\t",
        na_values="\\N",
        usecols=["nconst", "primaryName", "birthYear"],
        dtype={"nconst": "string", "primaryName": "string"},
        chunksize=1_000_000,
    )
    people = pd.concat(chunk[chunk["nconst"].isin(wanted)] for chunk in chunks)
    people["birthYear"] = pd.to_numeric(people["birthYear"], errors="coerce")
    return people.set_index("nconst")


def read_original_titles(tconsts) -> pd.Series:
    """originalTitle for each film, from title.basics."""
    basics = pd.read_csv(
        RAW_DIR / "title.basics.tsv.gz",
        sep="\t",
        na_values="\\N",
        usecols=["tconst", "originalTitle"],
        dtype="string",
    )
    basics = basics[basics["tconst"].isin(set(tconsts))]
    return basics.set_index("tconst")["originalTitle"]


# Track records ---------------------------------------------------------------

def track_record(pairs, rating, fit_ids, apply_ids, prefix: str, shrink: float = 5):
    """Score the films in apply_ids from the ratings of the films in fit_ids.

    Each person's score is their mean rating over fit films, shrunk toward the
    fit-set mean by `shrink` pseudo-films. A film's score is the mean over its
    people; `{prefix}_films` is the largest fit-film count among them. Films
    with nobody known get the fit-set mean and a count of 0.
    """
    fit = pairs[pairs["tconst"].isin(fit_ids)]
    prior = rating.loc[fit_ids].mean()
    stats = (
        fit.assign(r=fit["tconst"].map(rating))
        .groupby("nconst")["r"].agg(["sum", "count"])
    )
    apply = pairs[pairs["tconst"].isin(apply_ids)].join(stats, on="nconst")
    apply[["sum", "count"]] = apply[["sum", "count"]].fillna(0)
    apply["score"] = (apply["sum"] + shrink * prior) / (apply["count"] + shrink)
    per_film = apply.groupby("tconst").agg(score=("score", "mean"), films=("count", "max"))
    per_film = per_film.reindex(apply_ids)
    per_film["score"] = per_film["score"].fillna(prior)
    per_film["films"] = per_film["films"].fillna(0)
    return per_film.add_prefix(f"{prefix}_")


def oof_track_record(pairs, rating, train_ids, test_ids, prefix: str,
                     shrink: float = 5, folds: int = 5, seed: int = 42):
    """Out-of-fold scores for the training films, full-train scores for test."""
    train_ids = pd.Index(train_ids)
    train = pd.concat(
        track_record(pairs, rating, train_ids[fit], train_ids[held], prefix, shrink)
        for fit, held in KFold(folds, shuffle=True, random_state=seed).split(train_ids)
    ).loc[train_ids]
    test = track_record(pairs, rating, train_ids, pd.Index(test_ids), prefix, shrink)
    return train, test


def prior_track_record(pairs, rating, year, train_ids, apply_ids, prefix: str,
                       shrink: float = 5) -> pd.DataFrame:
    """Track records from each person's earlier training films only.

    A film released in year y is scored from the person's training films
    released in years strictly before y, so the feature uses only ratings of
    films that came out before it and never a test film's rating. Each
    person's score is that mean rating shrunk toward the training mean by
    `shrink` pseudo-films; a film's score is the mean over its people, and
    `{prefix}_films` is the largest earlier-film count among them. Films with
    no earlier training films for anyone get the training mean and a count
    of 0. Ratings are the snapshot's current averages, not the averages on
    the earlier films' own release dates.

    Unlike `oof_track_record`, no folds are needed: a film's own rating can
    never enter its own score, because it is not from an earlier year.
    """
    train_ids = pd.Index(train_ids)
    prior = float(rating.loc[train_ids].mean())

    # Running totals of each person's training ratings, by release year.
    fit = pairs[pairs["tconst"].isin(train_ids)].assign(
        year=lambda d: d["tconst"].map(year), r=lambda d: d["tconst"].map(rating))
    by_year = fit.groupby(["nconst", "year"])["r"].agg(["sum", "count"]).reset_index()
    by_year[["sum", "count"]] = by_year.groupby("nconst")[["sum", "count"]].cumsum()

    # For each (film, person), the totals over years strictly before the film's year.
    apply = pairs[pairs["tconst"].isin(pd.Index(apply_ids))].assign(
        year=lambda d: d["tconst"].map(year))
    merged = pd.merge_asof(
        apply.sort_values("year"), by_year.sort_values("year"),
        on="year", by="nconst", allow_exact_matches=False, direction="backward",
    )
    merged[["sum", "count"]] = merged[["sum", "count"]].fillna(0)
    merged["score"] = (merged["sum"] + shrink * prior) / (merged["count"] + shrink)

    per_film = merged.groupby("tconst").agg(score=("score", "mean"), films=("count", "max"))
    per_film = per_film.reindex(pd.Index(apply_ids))
    per_film["score"] = per_film["score"].fillna(prior)
    per_film["films"] = per_film["films"].fillna(0)
    return per_film.add_prefix(f"{prefix}_")


# Features that use no ratings ------------------------------------------------

def career_features(movies, directors, writers, birth_year) -> pd.DataFrame:
    """Director age, director's earlier films, and whether a director also wrote it.

    Uses the first-credited director. `director_prior_films` counts that
    director's films in `movies` from strictly earlier years.
    """
    lead = directors[directors["credit_order"].eq(0)].merge(
        movies[["tconst", "startYear"]], on="tconst"
    )
    every = directors.merge(movies[["tconst", "startYear"]], on="tconst")
    every = every.sort_values("startYear")
    years = every.groupby("nconst")["startYear"].apply(np.asarray)
    lead["director_prior_films"] = [
        int(np.searchsorted(years[n], y, side="left"))
        for n, y in zip(lead["nconst"], lead["startYear"])
    ]
    lead["director_age"] = lead["startYear"] - lead["nconst"].map(birth_year)
    lead.loc[~lead["director_age"].between(10, 100), "director_age"] = np.nan

    both = directors.merge(writers, on=["tconst", "nconst"])
    out = lead.set_index("tconst")[["director_age", "director_prior_films"]]
    out = out.reindex(movies["tconst"])
    out["director_prior_films"] = out["director_prior_films"].fillna(0)
    out["director_wrote"] = movies["tconst"].isin(both["tconst"]).astype(int).to_numpy()
    out["n_writers"] = (
        writers.groupby("tconst").size().reindex(movies["tconst"]).fillna(0).to_numpy()
    )
    return out


def title_features(movies, original_title) -> pd.DataFrame:
    """Whether the original-language title differs from the main IMDb title."""
    original = original_title.reindex(movies["tconst"]).to_numpy()
    retitled = pd.Series(original, dtype="string").ne(movies["primaryTitle"].to_numpy())
    return pd.DataFrame(
        {"retitled": retitled.fillna(False).astype(int).to_numpy()},
        index=pd.Index(movies["tconst"], name="tconst"),
    )
