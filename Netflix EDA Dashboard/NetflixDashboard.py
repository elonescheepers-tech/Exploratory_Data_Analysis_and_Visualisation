#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Netflix Dashboard Module
===========================================================

Author:
--------
E-Loné Scheepers

Purpose
-------
This module provides the ``NetflixDashboard`` class, which is
responsible for creating an interactive dashboard for exploring
the Netflix Titles Dataset.

The dashboard extends the functionality provided by the
``NetflixEDA`` and ``NetflixVisualizer`` classes by allowing
users to interactively filter and explore the Netflix catalogue.

The dashboard is designed to support advanced exploratory
data analysis by combining statistical summaries with
interactive visualizations.

Main Features
-------------
The dashboard provides interactive exploration of:

1. Netflix content types
2. Release years
3. Netflix ratings
4. Genres
5. Production countries
6. Content growth over time
7. Content type trends
8. Genre distributions
9. Country distributions
10. Movie duration
11. Key descriptive statistics

Dependencies
------------
pandas
    Used for data manipulation and filtering.

numpy
    Used for numerical operations.

matplotlib
    Used for static visualizations where required.

plotly
    Used for interactive visualizations.

dash
    Used to create the interactive web-based dashboard.

Notes
-----
The dashboard expects a cleaned and prepared pandas DataFrame.

The recommended workflow is:

    1. Load the original Netflix dataset.
    2. Clean and transform the dataset.
    3. Pass the cleaned dataset to NetflixEDA.
    4. Perform descriptive and statistical analysis.
    5. Pass the cleaned dataset to NetflixVisualizer.
    6. Create static visualizations.
    7. Pass the cleaned dataset to NetflixDashboard.
    8. Launch the interactive dashboard.

The dashboard should not be used as a replacement for
statistical analysis. Instead, it provides an interactive
interface for exploring patterns identified through the
statistical and visual analysis.
"""


# ============================================================
# IMPORT REQUIRED LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import webbrowser

import plotly.express as px
import plotly.graph_objects as go
from NetflixEDA import NetflixEDA

from dash import (
    Dash,
    dcc,
    html,
    Input,
    Output
)


class NetflixDashboard:
    """
    Create an interactive dashboard for exploring the
    Netflix Titles Dataset.

    Parameters
    ----------
    df : pandas.DataFrame
        A cleaned and prepared Netflix dataset.

    Attributes
    ----------
    df : pandas.DataFrame
        A copy of the input Netflix dataset.

    app : dash.Dash
        The Dash application used to run the dashboard.

    Examples
    --------
    >>> dashboard = NetflixDashboard(df)
    >>> dashboard.run()
    """

    # ========================================================
    # 1. INITIALISATION
    # ========================================================

    def __init__(self, df, statistical_results=None):
        """
        Initialize the NetflixDashboard object.

        Parameters
        ----------
        df : pandas.DataFrame
            The cleaned and prepared Netflix dataset.

        Raises
        ------
        TypeError
            Raised when ``df`` is not a pandas DataFrame.

        Notes
        -----
        A copy of the DataFrame is created to prevent the
        dashboard from modifying the original dataset.
        """

        # ----------------------------------------------------
        # Validate input
        # ----------------------------------------------------

        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                "The input data must be a pandas DataFrame."
            )

        # ----------------------------------------------------
        # Create a copy of the dataset
        # ----------------------------------------------------

        self.df = df.copy()

        # ----------------------------------------------------
        # Create Dash application
        # ----------------------------------------------------

        self.app = Dash(
            __name__
        )

        # ----------------------------------------------------
        # Prepare data
        # ----------------------------------------------------

        self._prepare_data()
         
        # ----------------------------------------------------
        # Save statistical results
        # ----------------------------------------------------
        
        self.statistical_results = statistical_results

        # ----------------------------------------------------
        # Build dashboard layout
        # ----------------------------------------------------

        self._create_layout()

        # ----------------------------------------------------
        # Register callbacks
        # ----------------------------------------------------

        self._register_callbacks()

        print(
            "NetflixDashboard object created successfully."
        )

        print(
            f"Dataset contains "
            f"{self.df.shape[0]:,} rows and "
            f"{self.df.shape[1]:,} columns."
        )

    # ========================================================
    # 2. DATA PREPARATION
    # ========================================================

    def _prepare_data(self):
        """
        Prepare data required by the interactive dashboard.

        This method performs basic transformations required
        for filtering and visualization.

        Operations include:

        - Converting ``date_added`` to datetime.
        - Creating ``year_added``.
        - Extracting movie duration.
        - Extracting number of TV show seasons.

        Notes
        -----
        This method is intended to work with data that has
        already undergone primary cleaning.

        The method uses ``errors='coerce'`` when converting
        dates so invalid date values become missing values
        instead of causing the dashboard to fail.
        """

        # ----------------------------------------------------
        # Convert date_added to datetime
        # ----------------------------------------------------

        if "date_added" in self.df.columns:

            self.df["date_added"] = pd.to_datetime(
                self.df["date_added"],
                errors="coerce"
            )

            # Extract year added to Netflix.
            self.df["year_added"] = (
                self.df["date_added"]
                .dt.year
            )

        # ----------------------------------------------------
        # Extract movie duration
        # ----------------------------------------------------

        if (
            "duration" in self.df.columns
            and "movie_duration" not in self.df.columns
        ):

            self.df["movie_duration"] = (
                self.df["duration"]
                .astype(str)
                .str.extract(
                    r"(\d+)\s*min",
                    expand=False
                )
                .astype(float)
            )

        # ----------------------------------------------------
        # Extract number of TV show seasons
        # ----------------------------------------------------

        if (
            "duration" in self.df.columns
            and "seasons" not in self.df.columns
        ):

            self.df["seasons"] = (
                self.df["duration"]
                .astype(str)
                .str.extract(
                    r"(\d+)\s*Season",
                    expand=False
                )
                .astype(float)
            )

    # ========================================================
    # 3. DASHBOARD LAYOUT
    # ========================================================

    def _create_layout(self):
        """
        Create the layout of the interactive dashboard.

        The layout contains:

        - Dashboard title
        - Introductory description
        - Content type filter
        - Release year filter
        - Rating filter
        - Genre filter
        - Country filter
        - Summary statistics
        - Content type chart
        - Content growth chart
        - Genre chart
        - Country chart
        - Duration distribution chart

        Notes
        -----
        The layout is created using Dash HTML components.
        """

        # ----------------------------------------------------
        # Generate filter options
        # ----------------------------------------------------

        type_options = []

        if "type" in self.df.columns:

            type_options = [
                {
                    "label": value,
                    "value": value
                }
                for value in sorted(
                    self.df["type"]
                    .dropna()
                    .unique()
                )
            ]

        rating_options = []

        if "rating" in self.df.columns:

            rating_options = [
                {
                    "label": value,
                    "value": value
                }
                for value in sorted(
                    self.df["rating"]
                    .dropna()
                    .unique()
                )
            ]

        # ----------------------------------------------------
        # Create year options
        # ----------------------------------------------------

        year_options = []

        if "release_year" in self.df.columns:

            years = sorted(
                self.df["release_year"]
                .dropna()
                .unique()
            )

            year_options = [
                {
                    "label": str(int(year)),
                    "value": int(year)
                }
                for year in years
            ]

        # ----------------------------------------------------
        # Create layout
        # ----------------------------------------------------

        self.app.layout = html.Div(
            [

                # ------------------------------------------------
                # Dashboard heading
                # ------------------------------------------------

                html.H1(
                    "Netflix Content Explorer",
                    style={
                        "textAlign": "center"
                    }
                ),

                html.P(
                    "An interactive exploratory analysis "
                    "of the Netflix Titles Dataset.",
                    style={
                        "textAlign": "center"
                    }
                ),

                # ------------------------------------------------
                # Filters
                # ------------------------------------------------

                html.H2(
                    "Explore the Netflix Catalogue"
                ),

                html.Div(
                    [

                        # Content type filter
                        html.Div(
                            [

                                html.Label(
                                    "Content Type"
                                ),

                                dcc.Dropdown(
                                    id="type-filter",
                                    options=type_options,
                                    multi=True,
                                    placeholder=(
                                        "Select content type"
                                    )
                                )

                            ],
                            style={
                                "width": "19%",
                                "display": "inline-block",
                                "marginRight": "1%"
                            }
                        ),

                        # Rating filter
                        html.Div(
                            [

                                html.Label(
                                    "Rating"
                                ),

                                dcc.Dropdown(
                                    id="rating-filter",
                                    options=rating_options,
                                    multi=True,
                                    placeholder=(
                                        "Select rating"
                                    )
                                )

                            ],
                            style={
                                "width": "19%",
                                "display": "inline-block",
                                "marginRight": "1%"
                            }
                        ),

                        # Release year filter
                        html.Div(
                            [

                                html.Label(
                                    "Release Year"
                                ),

                                dcc.RangeSlider(
                                    id="year-filter",
                                    min=(
                                        min(years)
                                        if year_options
                                        else 1900
                                    ),
                                    max=(
                                        max(years)
                                        if year_options
                                        else 2026
                                    ),
                                    value=[
                                        (
                                            min(years)
                                            if year_options
                                            else 1900
                                        ),
                                        (
                                            max(years)
                                            if year_options
                                            else 2026
                                        )
                                    ],
                                    marks=None,
                                    tooltip={
                                        "placement": "bottom",
                                        "always_visible": True
                                    }
                                )

                            ],
                            style={
                                "width": "58%",
                                "display": "inline-block",
                                "verticalAlign": "top"
                            }
                        )

                    ],
                    style={
                        "marginBottom": "30px"
                    }
                ),

                # ------------------------------------------------
                # Summary statistics
                # ------------------------------------------------

                html.Div(
                    id="summary-statistics"
                ),

                # ------------------------------------------------
                # Content type chart
                # ------------------------------------------------

                dcc.Graph(
                    id="content-type-chart"
                ),

                # ------------------------------------------------
                # Content growth chart
                # ------------------------------------------------

                dcc.Graph(
                    id="content-growth-chart"
                ),

                # ------------------------------------------------
                # Genre chart
                # ------------------------------------------------

                dcc.Graph(
                    id="genre-chart"
                ),

                # ------------------------------------------------
                # Country chart
                # ------------------------------------------------

                dcc.Graph(
                    id="country-chart"
                ),

                # ------------------------------------------------
                # Movie duration chart
                # ------------------------------------------------

                dcc.Graph(
                    id="duration-chart"
                )

            ],
            style={
                "padding": "30px"
            }
        )

    # ========================================================
    # 4. FILTER DATA
    # ========================================================

    def _filter_data(
        self,
        selected_types,
        selected_ratings,
        year_range
    ):
        """
        Filter the dataset according to the selected
        dashboard controls.

        Parameters
        ----------
        selected_types : list or None
            Selected Netflix content types.

        selected_ratings : list or None
            Selected content ratings.

        year_range : list
            Minimum and maximum release years.

        Returns
        -------
        pandas.DataFrame
            Filtered dataset.
        """

        # Start with complete dataset.
        filtered_df = self.df.copy()

        # ----------------------------------------------------
        # Filter content type
        # ----------------------------------------------------

        if (
            selected_types
            and "type" in filtered_df.columns
        ):

            filtered_df = filtered_df[
                filtered_df["type"].isin(
                    selected_types
                )
            ]

        # ----------------------------------------------------
        # Filter ratings
        # ----------------------------------------------------

        if (
            selected_ratings
            and "rating" in filtered_df.columns
        ):

            filtered_df = filtered_df[
                filtered_df["rating"].isin(
                    selected_ratings
                )
            ]

        # ----------------------------------------------------
        # Filter release year
        # ----------------------------------------------------

        if (
            year_range
            and "release_year" in filtered_df.columns
        ):

            filtered_df = filtered_df[
                (
                    filtered_df["release_year"]
                    >= year_range[0]
                )
                &
                (
                    filtered_df["release_year"]
                    <= year_range[1]
                )
            ]

        return filtered_df

    # ========================================================
    # 5. REGISTER CALLBACKS
    # ========================================================

    def _register_callbacks(self):
        """
        Register interactive Dash callbacks.

        The callback updates all dashboard visualizations
        whenever the user changes one of the filters.

        Outputs include:

        - Summary statistics
        - Content type chart
        - Content growth chart
        - Genre chart
        - Country chart
        - Duration chart
        """

        @self.app.callback(

            [
                Output(
                    "summary-statistics",
                    "children"
                ),

                Output(
                    "content-type-chart",
                    "figure"
                ),

                Output(
                    "content-growth-chart",
                    "figure"
                ),

                Output(
                    "genre-chart",
                    "figure"
                ),

                Output(
                    "country-chart",
                    "figure"
                ),

                Output(
                    "duration-chart",
                    "figure"
                )
            ],

            [
                Input(
                    "type-filter",
                    "value"
                ),

                Input(
                    "rating-filter",
                    "value"
                ),

                Input(
                    "year-filter",
                    "value"
                )
            ]
        )

        def update_dashboard(
            selected_types,
            selected_ratings,
            year_range
        ):
            """
            Update the dashboard based on the selected filters.

            Parameters
            ----------
            selected_types : list
                Selected content types.

            selected_ratings : list
                Selected ratings.

            year_range : list
                Selected release-year range.

            Returns
            -------
            tuple
                Updated dashboard components and charts.
            """

            # ------------------------------------------------
            # Filter data
            # ------------------------------------------------

            filtered_df = self._filter_data(
                selected_types,
                selected_ratings,
                year_range
            )

            # ------------------------------------------------
            # Summary statistics
            # ------------------------------------------------

            total_titles = len(
                filtered_df
            )

            if "type" in filtered_df.columns:

                total_movies = (
                    filtered_df["type"]
                    .eq("Movie")
                    .sum()
                )

                total_tv_shows = (
                    filtered_df["type"]
                    .eq("TV Show")
                    .sum()
                )

            else:

                total_movies = 0
                total_tv_shows = 0

            summary = html.Div(
                [

                    html.H3(
                        "Current Dataset Summary"
                    ),

                    html.P(
                        f"Total titles: "
                        f"{total_titles:,}"
                    ),

                    html.P(
                        f"Movies: "
                        f"{total_movies:,}"
                    ),

                    html.P(
                        f"TV Shows: "
                        f"{total_tv_shows:,}"
                    )

                ]
            )

            # ------------------------------------------------
            # Content type chart
            # ------------------------------------------------

            if "type" in filtered_df.columns:

                type_counts = (
                    filtered_df["type"]
                    .value_counts()
                    .reset_index()
                )

                type_counts.columns = [
                    "type",
                    "count"
                ]

                content_type_fig = px.bar(
                    type_counts,
                    x="type",
                    y="count",
                    title=(
                        "Netflix Content Type Distribution"
                    )
                )

            else:

                content_type_fig = go.Figure()

            # ------------------------------------------------
            # Content growth chart
            # ------------------------------------------------

            if (
                "year_added" in filtered_df.columns
            ):

                growth_data = (
                    filtered_df
                    .dropna(
                        subset=[
                            "year_added"
                        ]
                    )
                    .groupby(
                        "year_added"
                    )
                    .size()
                    .reset_index(
                        name="count"
                    )
                )

                content_growth_fig = px.line(
                    growth_data,
                    x="year_added",
                    y="count",
                    markers=True,
                    title=(
                        "Netflix Content Added Over Time"
                    )
                )

            else:

                content_growth_fig = go.Figure()

            # ------------------------------------------------
            # Genre chart
            # ------------------------------------------------

            if "listed_in" in filtered_df.columns:

                genre_data = (
                    filtered_df["listed_in"]
                    .dropna()
                    .str.split(",")
                    .explode()
                    .str.strip()
                    .value_counts()
                    .head(15)
                    .reset_index()
                )

                genre_data.columns = [
                    "genre",
                    "count"
                ]

                genre_fig = px.bar(
                    genre_data,
                    x="count",
                    y="genre",
                    orientation="h",
                    title=(
                        "Top Netflix Genres"
                    )
                )

            else:

                genre_fig = go.Figure()

            # ------------------------------------------------
            # Country chart
            # ------------------------------------------------

            if "country" in filtered_df.columns:

                country_data = (
                    filtered_df["country"]
                    .dropna()
                    .str.split(",")
                    .explode()
                    .str.strip()
                    .value_counts()
                    .head(15)
                    .reset_index()
                )

                country_data.columns = [
                    "country",
                    "count"
                ]

                country_fig = px.bar(
                    country_data,
                    x="count",
                    y="country",
                    orientation="h",
                    title=(
                        "Top Countries Represented "
                        "in the Netflix Catalogue"
                    )
                )

            else:

                country_fig = go.Figure()

            # ------------------------------------------------
            # Movie duration chart
            # ------------------------------------------------

            if (
                "movie_duration"
                in filtered_df.columns
            ):

                duration_data = (
                    filtered_df[
                        "movie_duration"
                    ]
                    .dropna()
                )

                duration_fig = px.histogram(
                    duration_data,
                    x=duration_data,
                    nbins=30,
                    title=(
                        "Distribution of Movie Durations"
                    )
                )

            else:

                duration_fig = go.Figure()

            # ------------------------------------------------
            # Return updated dashboard
            # ------------------------------------------------

            return (
                summary,
                content_type_fig,
                content_growth_fig,
                genre_fig,
                country_fig,
                duration_fig
            )

    # ========================================================
    # 6. RUN DASHBOARD
    # ========================================================

    
    def run(
        self,
        debug=False,
        host="127.0.0.1",
        port=8050
    ):
        """
        Launch the interactive Netflix dashboard and
        automatically open it in the default web browser.
    
        Parameters
        ----------
        debug : bool, default=False
            If True, Dash runs in debug mode.
    
        host : str, default="127.0.0.1"
            The host address used by the dashboard.
    
        port : int, default=8050
            The port used to access the dashboard.
    
        Returns
        -------
        None
            Starts the Dash application and opens the
            dashboard in the default web browser.
    
        Notes
        -----
        The browser is opened using Python's built-in
        ``webbrowser`` module.
    
        A short delay is used before opening the browser.
        This gives the Dash development server enough time
        to start before the browser attempts to connect.
    
        Example
        -------
        >>> dashboard.run()
        """
    
        import threading
        import time
    
        # --------------------------------------------------------
        # Construct dashboard URL
        # --------------------------------------------------------
    
        dashboard_url = (
            f"http://{host}:{port}"
        )
    
        # --------------------------------------------------------
        # Define function to open the browser
        # --------------------------------------------------------
    
        def open_browser():
            """
            Wait briefly for the Dash server to start,
            then open the dashboard in the default browser.
            """
    
            time.sleep(1.5)
    
            webbrowser.open_new(
                dashboard_url
            )
    
        # --------------------------------------------------------
        # Display startup information
        # --------------------------------------------------------
    
        print(
            "Starting Netflix interactive dashboard..."
        )
    
        print(
            f"Dashboard available at "
            f"{dashboard_url}"
        )
    
        print(
            "Opening dashboard in your default web browser..."
        )
    
        # --------------------------------------------------------
        # Start browser-opening thread
        # --------------------------------------------------------
    
        threading.Timer(
            1.5,
            open_browser
        ).start()
    
        # --------------------------------------------------------
        # Start Dash application
        # --------------------------------------------------------
    
        self.app.run(
            debug=debug,
            host=host,
            port=port
        )


if __name__ == "__main__":

   
    # --------------------------------------------------------
    # LOAD THE NETFLIX DATASET
    # --------------------------------------------------------
    
    df = pd.read_csv(
        "netflix_titles.csv"
    )
    
    
    # --------------------------------------------------------
    # CREATE THE EDA OBJECT
    # --------------------------------------------------------
    
    eda = NetflixEDA(
        df
    )
    
    
    # --------------------------------------------------------
    # RUN THE STATISTICAL ANALYSIS
    # --------------------------------------------------------
    
    statistical_results = (
        eda.calculate_descriptive_statistics()
    )
    
    
    # --------------------------------------------------------
    # CREATE THE DASHBOARD
    # --------------------------------------------------------
    
    dashboard = NetflixDashboard(
        df,
        statistical_results
    )
    
    
    # --------------------------------------------------------
    # RUN THE DASHBOARD
    # --------------------------------------------------------
    
    dashboard.run()

   