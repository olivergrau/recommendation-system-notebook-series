# src/feature_engineering/content_features.py

import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack, save_npz
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib


class ContentFeatureEngineer:
    """
    Loads enriched movie metadata and produces a unified sparse feature matrix X_items.
    """

    def __init__(
        self,
        input_csv_path: str,
        artifacts_dir: str = "artifacts",
        tag_tfidf_kwargs: dict = None,
        overview_tfidf_kwargs: dict = None,
        top_n_languages: int = 10,
        top_n_countries: int = 10,
        norm: str = "minmax",
        use_popularity_features = True
    ):
        """
        Parameters
        ----------
        input_csv_path : str
            Path to cleaned enriched movies CSV (including tags_by_users).
        artifacts_dir : str
            Directory in which to save outputs and vectorizers.
        tag_tfidf_kwargs : dict
            Keyword args for TfidfVectorizer on tags_by_users.
        overview_tfidf_kwargs : dict
            Keyword args for TfidfVectorizer on overview.
        top_n_languages : int
            Keep only top N languages for one hot encoding. Others map to 'other'.
        top_n_countries : int
            Keep only top N countries for one hot encoding. Others map to 'other'.
        """
        self.input_csv_path = input_csv_path
        self.artifacts_dir = artifacts_dir
        os.makedirs(self.artifacts_dir, exist_ok=True)
        self.norm = norm        
        self.use_popularity_features = use_popularity_features

        # default TFIDF settings if none provided
        self.tag_tfidf_kwargs = tag_tfidf_kwargs or {
            "token_pattern": r"\b\w+\b",
            "lowercase": True,
            "stop_words": "english",
            "max_features": 500,
            "min_df": 5,
            "max_df": 0.8,
        }
        self.overview_tfidf_kwargs = overview_tfidf_kwargs or {
            "max_features": 5000,
            "lowercase": True,
            "stop_words": "english",
            "token_pattern": r"\b\w+\b",
            "min_df": 5,
            "max_df": 0.85,
        }

        self.top_n_languages = top_n_languages
        self.top_n_countries = top_n_countries

        # placeholders for later
        self.movies_df: pd.DataFrame = None
        self.tag_vectorizer: TfidfVectorizer = None
        self.overview_vectorizer: TfidfVectorizer = None
        self.X_tags: csr_matrix = None
        self.X_overview: csr_matrix = None
        self.X_structured: csr_matrix = None
        self.X_items: csr_matrix = None
        self.feature_names: list[str] = []


    def load_metadata(self) -> None:
        """Loads the enriched movies CSV into a DataFrame."""
        df = pd.read_csv(self.input_csv_path, on_bad_lines="skip")
        df.fillna("", inplace=True)
        self.movies_df = df

        # Shuffle the DataFrame to ensure randomness
        self.movies_df = self.movies_df.sample(frac=1, random_state=42).reset_index(drop=True)

        print(f"Loaded {len(df):,} movies from {self.input_csv_path}")


    def clean_metadata(self) -> None:
        """Drops sparse or unneeded columns and prepares text fields."""
        drop_cols = [
            "tagline", "imdb_id", "original_title",
            "title_y", "tmdbId"
        ]
        self.movies_df.drop(
            columns=[c for c in drop_cols if c in self.movies_df.columns],
            inplace=True,
            errors="ignore"
        )

        # Ensure key text fields are clean
        text_columns = ['overview', 'tags_by_users']
        for col in text_columns:
            if col in self.movies_df.columns:
                self.movies_df[col] = self.movies_df[col].fillna("").astype(str)

        self.movies_df.reset_index(drop=True, inplace=True)

    def encode_genres(self) -> None:
        """Multi-hot encodes the ‘genres’ column."""
        movies_df = self.movies_df

        # Step 1: Split genres into lists (assumes '|' as delimiter)
        movies_df['genres_list'] = movies_df['genres'].fillna('').apply(lambda x: x.split('|'))

        mlb = MultiLabelBinarizer()
        genre_encoded = mlb.fit_transform(movies_df['genres_list'])

        # Step 3: Create a DataFrame from the encoded matrix
        genre_df = pd.DataFrame(genre_encoded, columns=[f"genre_{g}" for g in mlb.classes_])
        genre_df.index = movies_df.index  # align indices

        # Step 4: Concatenate to original DataFrame
        self.movies_df = pd.concat([movies_df, genre_df], axis=1)

        # Drop original genre columns (raw and parsed)
        self.movies_df.drop(columns=['genres', 'genres_list'], inplace=True)


    def encode_language_country(self) -> None:
        """One hot encodes top N languages and countries grouping rare ones."""
        movies_df = self.movies_df
        
        # Utility function to simplify rare categories
        def group_rare_categories(series, top_n=10, label="other"):
            top_categories = series.value_counts().nlargest(top_n).index
            return series.apply(lambda x: x if x in top_categories else label)

        # Handle original_language
        if 'original_language' in movies_df.columns:
            movies_df['original_language'] = movies_df['original_language'].fillna("unknown")
            movies_df['original_language_grouped'] = group_rare_categories(movies_df['original_language'], top_n=10)

        # Handle origin_country
        if 'origin_country' in movies_df.columns:
            movies_df['origin_country'] = movies_df['origin_country'].fillna("Unknown")
            movies_df['origin_country_grouped'] = group_rare_categories(movies_df['origin_country'], top_n=10)

        # Apply one-hot encoding
        encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

        categorical_input = movies_df[['original_language_grouped', 'origin_country_grouped']]
        encoded_array = encoder.fit_transform(categorical_input)
        encoded_df = pd.DataFrame(
            encoded_array,
            columns=encoder.get_feature_names_out(),
            index=movies_df.index
        )

        # Concatenate encoded columns to DataFrame
        self.movies_df = pd.concat([movies_df, encoded_df], axis=1)

        # Drop raw/grouped columns (optional)
        self.movies_df.drop(columns=[
            'original_language', 'origin_country',
            'original_language_grouped', 'origin_country_grouped'
        ], inplace=True)


    def vectorize_tags(self) -> None:
        """TF-IDF vectorizes the ‘tags_by_users’ column."""
        vec = TfidfVectorizer(**self.tag_tfidf_kwargs)
        self.X_tags = vec.fit_transform(self.movies_df["tags_by_users"])
        self.tag_vectorizer = vec
        print(f"Tag features: {self.X_tags.shape[1]}")


    def vectorize_overview(self) -> None:
        """TF-IDF vectorizes the ‘overview’ column."""
        vec = TfidfVectorizer(**self.overview_tfidf_kwargs)
        self.X_overview = vec.fit_transform(self.movies_df["overview"])
        self.overview_vectorizer = vec
        print(f"Overview features: {self.X_overview.shape[1]}")


    def normalize_numerical(self, method: str = "minmax") -> None:
        """
        Normalizes numerical features using either min-max or z-score scaling.

        Parameters
        ----------
        method : str
            One of "minmax" or "zscore". Determines the normalization strategy.
        """
        assert method in ("minmax", "zscore"), "Normalization method must be 'minmax' or 'zscore'"

        movies_df = self.movies_df

        # Extract release year
        if 'release_date' in movies_df.columns:
            movies_df['release_date'] = pd.to_datetime(movies_df['release_date'], errors='coerce')
            movies_df['release_year'] = movies_df['release_date'].dt.year

        numerical_cols = ['budget', 'runtime', 'release_year']
        if self.use_popularity_features:
            numerical_cols += ['vote_count', 'vote_average', 'popularity']

        print(f"Numerical features included: {numerical_cols}")

        for col in numerical_cols:
            if col in movies_df.columns:
                # Clean and impute
                movies_df[col] = pd.to_numeric(movies_df[col], errors='coerce')
                median_val = movies_df[col].median()
                movies_df[col] = movies_df[col].fillna(median_val)

                norm_col = f'{col}_norm'

                if method == "minmax":
                    col_min = movies_df[col].min()
                    col_max = movies_df[col].max()
                    range_val = col_max - col_min if col_max != col_min else 1.0
                    movies_df[norm_col] = (movies_df[col] - col_min) / range_val
                    print(f"✅ Min-Max normalized '{col}' → '{norm_col}'")

                elif method == "zscore":
                    mean = movies_df[col].mean()
                    std = movies_df[col].std()
                    std = std if std != 0 else 1.0
                    movies_df[norm_col] = (movies_df[col] - mean) / std
                    print(f"✅ Z-Score normalized '{col}' → '{norm_col}'")

        self.movies_df = movies_df



    def build_structured_matrix(self) -> None:
        """Assembles multi hot and normalized features into a CSR matrix."""
        df = self.movies_df
        cols = [
            c for c in df.columns
            if c.startswith(("genre_", "original_lang", "origin_country_group")) or c.endswith("_norm")
        ]
        mat = df[cols].astype(np.float32).values
        self.X_structured = csr_matrix(mat)
        print(f"Structured features: {self.X_structured.shape[1]}")


    def combine_all(self) -> None:
        """Concatenates structured, tag and overview matrices into X_items."""
        assert self.X_structured is not None
        assert self.X_tags is not None
        assert self.X_overview is not None

        self.X_items = hstack(
            [self.X_structured, self.X_tags, self.X_overview],
            format="csr"
        )
        # build feature name list
        self.feature_names = (
            [*[
                c for c in self.movies_df.columns
                if c.startswith(("genre_", "original_lang", "origin_country_group")) or c.endswith("_norm")
            ]] +
            [f"tag:{t}" for t in self.tag_vectorizer.get_feature_names_out()] +
            [f"overview:{w}" for w in self.overview_vectorizer.get_feature_names_out()]
        )
        # print out feature names
        print(f"Feature names: {self.feature_names[:30]}... + {len(self.feature_names) - 10} more")
        print(f"Combined features: {self.X_items.shape[1]}")


    def save_outputs(self) -> None:
        """Writes X_items, movies_df, vectorizers and feature names to artifacts."""
        # ensure X_items built
        assert self.X_items is not None

        # 1. sparse matrix
        save_npz(os.path.join(self.artifacts_dir, "X_items.npz"), self.X_items)

        # 2. metadata
        self.movies_df.to_csv(os.path.join(self.artifacts_dir, "movies_metadata_aligned.csv"), index=False)

        # 3. vectorizers
        joblib.dump(self.tag_vectorizer, os.path.join(self.artifacts_dir, "tag_vectorizer.pkl"))
        joblib.dump(self.overview_vectorizer, os.path.join(self.artifacts_dir, "overview_vectorizer.pkl"))

        # 4. feature names
        with open(os.path.join(self.artifacts_dir, "X_items_feature_names.txt"), "w") as f:
            for name in self.feature_names:
                f.write(name + "\n")

        # Create movieId → row_index mapping as a Series
        movie_id_mapping = pd.Series(
            data=np.arange(len(self.movies_df)),
            index=self.movies_df["movieId"],
            name="row_index"
        )

        # Save directly to CSV
        movie_id_mapping.to_csv(os.path.join(self.artifacts_dir, "movie_id_mapping.csv"), header=True)
        print(f"Movie ID mapping saved to {os.path.join(self.artifacts_dir, 'movie_id_mapping.csv')}")

        # Also save reverse mapping: row_index → movieId
        idx_to_movie_df = pd.DataFrame({
            'row_index': np.arange(len(self.movies_df)),
            'movieId': self.movies_df["movieId"].values
        })
        idx_to_movie_df.to_csv(os.path.join(self.artifacts_dir, "idx_to_movie_id.csv"), index=False)
        print("Reverse movie index mapping saved.")

        print(f"All artifacts written to {self.artifacts_dir}")


    def run_full_pipeline(self) -> None:
        """Convenience method that executes all steps in order."""
        self.load_metadata()
        self.clean_metadata()
        self.encode_genres()
        self.encode_language_country()
        self.normalize_numerical(self.norm)
        self.vectorize_tags()
        self.vectorize_overview()
        self.build_structured_matrix()
        self.combine_all()
        self.save_outputs()
