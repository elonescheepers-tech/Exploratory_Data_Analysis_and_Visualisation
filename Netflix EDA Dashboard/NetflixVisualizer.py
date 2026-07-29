#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Netflix Visualizer Module
===========================================================

Author:
--------
E-Loné Scheepers

Purpose
-------
This module provides the ``NetflixVisualizer`` class, which is
responsible for creating static visualizations for exploratory
data analysis of the Netflix Titles Dataset.

The visualizations produced by this module support the analysis
presented in the Netflix exploratory data analysis assignment.

The class focuses on the following areas:

1. Content type distribution
2. Rating distribution
3. Genre distribution
4. Movie duration
5. Release year distribution
6. Content growth over time
7. Content type trends over time
8. Geographic content distribution
9. Country and genre relationships
10. Numerical correlation analysis
11. Outlier exploration


Expected Input
---------------
The class expects a cleaned and prepared pandas DataFrame
containing the Netflix Titles Dataset.

Depending on the visualization being generated, the DataFrame
may contain columns such as:

- ``show_id``
- ``type``
- ``title``
- ``director``
- ``country``
- ``date_added``
- ``release_year``
- ``rating``
- ``duration``
- ``listed_in``
- ``movie_duration``
- ``content_age``



Dependencies
------------
pandas
    Used for data manipulation and preparation.

numpy
    Used for numerical operations.

matplotlib
    Used to create static visualizations.

seaborn
    Used for selected advanced visualizations, including
    heatmaps.

Notes
-----
The class does not modify the original DataFrame supplied by
the user. A copy of the DataFrame is created during
initialization.

Statistical calculations should primarily be performed by the
``NetflixEDA`` class, while this class focuses on visual
representation and visual exploration.
===========================================================
"""


# ============================================================
# IMPORT REQUIRED LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


class NetflixVisualizer:
    """
    Create static visualizations for exploratory analysis of
    the Netflix Titles Dataset.

    Parameters
    ----------
    df : pandas.DataFrame
        A cleaned and prepared Netflix dataset.

    Attributes
    ----------
    df : pandas.DataFrame
        A copy of the input Netflix dataset used for creating
        visualizations.

    Examples
    --------
    >>> visualizer = NetflixVisualizer(df)
    >>> visualizer.plot_content_types()
    >>> visualizer.plot_genres()
    >>> visualizer.plot_ratings()
    """

    def __init__(self, df):
        """
        Initialize the NetflixVisualizer object.

        Parameters
        ----------
        df : pandas.DataFrame
            The Netflix dataset that will be visualized.

        Raises
        ------
        TypeError
            Raised when ``df`` is not a pandas DataFrame.

        Notes
        -----
        A copy of the DataFrame is created to ensure that
        visualization operations do not accidentally modify
        the original dataset.
        """

        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                "The input data must be a pandas DataFrame."
            )

        self.df = df.copy()

        print(
            "NetflixVisualizer object created successfully."
        )

        print(
            f"Dataset contains "
            f"{self.df.shape[0]:,} rows and "
            f"{self.df.shape[1]:,} columns."
        )

    def plot_content_types(self):
        """
        Create a bar chart showing the distribution of
        Movies and TV Shows in the Netflix catalogue.

        This visualization supports the research question:

            Is Netflix more focused on movies or television
            series?

        Assignment relevance
        --------------------
        Section 3.3: Distribution Analysis

        Returns
        -------
        matplotlib.axes.Axes
            The axes object containing the visualization.
        """

        if "type" not in self.df.columns:
            raise ValueError(
                "Column 'type' was not found."
            )

        counts = self.df["type"].value_counts()

        fig, ax = plt.subplots(
            figsize=(8, 6)
        )

        counts.plot(
            kind="bar",
            ax=ax
        )

        ax.set_title(
            "Distribution of Netflix Content Types"
        )

        ax.set_xlabel(
            "Content Type"
        )

        ax.set_ylabel(
            "Number of Titles"
        )

        plt.xticks(
            rotation=0
        )

        plt.tight_layout()

        plt.show()

        return ax

