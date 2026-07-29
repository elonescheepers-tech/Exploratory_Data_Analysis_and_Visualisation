#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===========================================================
Netflix Exploratory Data Analysis (EDA) Toolkit

Author:
--------
E-Loné Scheepers

Description:
------------
This module provides a reusable class for exploring the
Netflix Titles dataset.

The purpose of this class is to support exploratory data
analysis by applying:

- Data cleaning
- Feature engineering
- Descriptive statistics
- Measures of location
- Measures of variance
- Distribution analysis
- Correlation analysis
- Statistical association testing
- Data visualization


Dataset:
--------
Netflix Titles Dataset

Typical source:
Kaggle - Netflix Movies and TV Shows


Main analytical objectives:
---------------------------
1. Understand the structure of the dataset
2. Identify missing values and data quality issues
3. Explore distributions and variability
4. Identify relationships between variables
5. Create visualizations that reveal hidden patterns


Required libraries:
-------------------
pandas
numpy
matplotlib
seaborn
scipy
===========================================================
"""

# -----------------------------
# IMPORT REQUIRED LIBRARIES
# -----------------------------

import pandas as pd
import numpy as np

# Statistical functions
from scipy.stats import chi2_contingency


class NetflixEDA:
    """
    A class for performing Exploratory Data Analysis (EDA)
    and statistical analysis on the Netflix Titles Dataset.

    The class is designed to support the statistical components
    of the Netflix exploratory data analysis assignment.

    Main responsibilities:
        - Inspect the dataset
        - Generate descriptive statistics
        - Calculate measures of location
        - Calculate measures of variance
        - Analyse distributions
        - Analyse numerical correlations
        - Analyse categorical associations
        - Perform chi-square tests
        - Calculate Cramér's V

    Parameters
    ----------
    df : pandas.DataFrame
        A cleaned and prepared Netflix dataset.

    Example
    -------
    >>> eda = NetflixEDA(df)
    >>> eda.dataset_overview()
    >>> eda.location_statistics()
    >>> eda.variance_statistics()
    """

    # ========================================================
    # 1. INITIALISATION
    # ========================================================

    def __init__(self, df):
        """
        Initialise the NetflixEDA class.

        Parameters
        ----------
        df : pandas.DataFrame
            The Netflix dataset that will be analysed.

        Raises
        ------
        TypeError
            If the supplied object is not a pandas DataFrame.
        """

        # Check that the input is a DataFrame.
        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                "The input data must be a pandas DataFrame."
            )

        # Create a copy so that analysis does not
        # accidentally modify the original dataset.
        self.df = df.copy()

        print("NetflixEDA object created successfully.")
        print(f"Dataset contains {self.df.shape[0]:,} rows "
              f"and {self.df.shape[1]:,} columns.")

    # ========================================================
    # 2. DATASET OVERVIEW
    # ========================================================

    def dataset_overview(self):
        """
        Provide a high-level overview of the dataset.

        This method reports:
            - Number of observations
            - Number of variables
            - Column names
            - Data types
            - Missing values

        Returns
        -------
        dict
            A dictionary containing basic dataset information.
        """

        print("\n" + "=" * 60)
        print("DATASET OVERVIEW")
        print("=" * 60)

        # Number of rows and columns
        rows, columns = self.df.shape

        print(f"Number of observations: {rows:,}")
        print(f"Number of variables:   {columns:,}")

        print("\nColumn names:")
        print(self.df.columns.tolist())

        print("\nData types:")
        print(self.df.dtypes)

        print("\nMissing values:")
        missing_values = self.df.isnull().sum()

        # Only display columns that contain missing values.
        print(
            missing_values[missing_values > 0]
            .sort_values(ascending=False)
        )

        return {
            "rows": rows,
            "columns": columns,
            "data_types": self.df.dtypes,
            "missing_values": missing_values
        }

    # ========================================================
    # 3. NUMERICAL SUMMARY
    # ========================================================

    def numerical_summary(self):
        """
        Generate descriptive statistics for numerical variables.

        The summary includes:
            - Count
            - Mean
            - Standard deviation
            - Minimum
            - First quartile (25%)
            - Median (50%)
            - Third quartile (75%)
            - Maximum

        Returns
        -------
        pandas.DataFrame
            Descriptive statistics for numerical variables.
        """

        print("\n" + "=" * 60)
        print("NUMERICAL DESCRIPTIVE STATISTICS")
        print("=" * 60)

        summary = self.df.describe()

        print(summary)

        return summary

    # ========================================================
    # 4. CATEGORICAL SUMMARY
    # ========================================================

    def categorical_summary(self):
        """
        Generate descriptive statistics for categorical variables.

        The summary includes:
            - Count of non-missing observations
            - Number of unique values
            - Most frequent value
            - Frequency of most frequent value

        Returns
        -------
        pandas.DataFrame
            Descriptive statistics for categorical variables.
        """

        print("\n" + "=" * 60)
        print("CATEGORICAL DESCRIPTIVE STATISTICS")
        print("=" * 60)

        summary = self.df.describe(include="object").T

        print(summary)

        return summary

    # ========================================================
    # 5. MEASURES OF LOCATION
    # ========================================================

    def location_statistics(self):
        """
        Calculate measures of location for key Netflix variables.

        Measures of location describe the central or typical
        characteristics of a dataset.

        This method calculates:
            - Mean
            - Median
            - Mode

        Variables analysed where available:
            - release_year
            - movie_duration
            - content_age

        Returns
        -------
        pandas.DataFrame
            Mean, median, and mode for selected variables.
        """

        print("\n" + "=" * 60)
        print("MEASURES OF LOCATION")
        print("=" * 60)

        # List of possible numerical variables.
        possible_columns = [
            "release_year",
            "movie_duration",
            "content_age"
        ]

        # Only analyse columns that actually exist.
        available_columns = [
            column
            for column in possible_columns
            if column in self.df.columns
        ]

        if not available_columns:
            print(
                "No expected numerical variables were found."
            )
            return None

        results = []

        for column in available_columns:

            # Remove missing values before calculations.
            data = self.df[column].dropna()

            # Calculate mean.
            mean_value = data.mean()

            # Calculate median.
            median_value = data.median()

            # Calculate mode.
            mode_values = data.mode()

            # A variable can have more than one mode.
            if len(mode_values) > 0:
                mode_value = mode_values.iloc[0]
            else:
                mode_value = np.nan

            results.append({
                "Variable": column,
                "Mean": mean_value,
                "Median": median_value,
                "Mode": mode_value
            })

        results_df = pd.DataFrame(results)

        print(results_df)

        return results_df

    # ========================================================
    # 6. MEASURES OF VARIANCE
    # ========================================================

    def variance_statistics(self):
        """
        Calculate measures of variance for numerical variables.

        Measures include:
            - Variance
            - Standard deviation
            - Minimum
            - Maximum
            - Range
            - Interquartile range (IQR)

        The IQR is calculated as:

            IQR = Q3 - Q1

        Returns
        -------
        pandas.DataFrame
            Variance and dispersion statistics.
        """

        print("\n" + "=" * 60)
        print("MEASURES OF VARIANCE")
        print("=" * 60)

        possible_columns = [
            "release_year",
            "movie_duration",
            "content_age"
        ]

        available_columns = [
            column
            for column in possible_columns
            if column in self.df.columns
        ]

        results = []

        for column in available_columns:

            # Remove missing observations.
            data = self.df[column].dropna()

            # Calculate quartiles.
            q1 = data.quantile(0.25)
            q3 = data.quantile(0.75)

            # Calculate IQR.
            iqr = q3 - q1

            results.append({
                "Variable": column,
                "Variance": data.var(),
                "Standard Deviation": data.std(),
                "Minimum": data.min(),
                "Maximum": data.max(),
                "Range": data.max() - data.min(),
                "Q1": q1,
                "Q3": q3,
                "IQR": iqr
            })

        results_df = pd.DataFrame(results)

        print(results_df)

        return results_df

    # ========================================================
    # 7. CONTENT TYPE DISTRIBUTION
    # ========================================================

    def content_type_distribution(self):
        """
        Calculate the frequency and percentage of each
        Netflix content type.

        The expected categories are:
            - Movie
            - TV Show

        Returns
        -------
        pandas.DataFrame
            Counts and percentages by content type.
        """

        print("\n" + "=" * 60)
        print("CONTENT TYPE DISTRIBUTION")
        print("=" * 60)

        if "type" not in self.df.columns:
            print("Column 'type' was not found.")
            return None

        # Count each content type.
        counts = self.df["type"].value_counts()

        # Calculate percentages.
        percentages = (
            self.df["type"]
            .value_counts(normalize=True)
            .mul(100)
        )

        results = pd.DataFrame({
            "Count": counts,
            "Percentage": percentages.round(2)
        })

        print(results)

        return results

    # ========================================================
    # 8. RATING DISTRIBUTION
    # ========================================================

    def rating_distribution(self):
        """
        Calculate the frequency and percentage of Netflix
        titles by rating category.

        Returns
        -------
        pandas.DataFrame
            Rating counts and percentages.
        """

        print("\n" + "=" * 60)
        print("RATING DISTRIBUTION")
        print("=" * 60)

        if "rating" not in self.df.columns:
            print("Column 'rating' was not found.")
            return None

        counts = self.df["rating"].value_counts()

        percentages = (
            self.df["rating"]
            .value_counts(normalize=True)
            .mul(100)
        )

        results = pd.DataFrame({
            "Count": counts,
            "Percentage": percentages.round(2)
        })

        print(results)

        return results

    # ========================================================
    # 9. GENRE DISTRIBUTION
    # ========================================================

    def genre_distribution(self):
        """
        Calculate the frequency of Netflix genres.

        This method assumes that the 'listed_in' column contains
        comma-separated genre values.

        For example:

            "Dramas, International Movies"

        is split into:

            "Dramas"
            "International Movies"

        Returns
        -------
        pandas.Series
            Genre frequencies sorted from highest to lowest.
        """

        print("\n" + "=" * 60)
        print("GENRE DISTRIBUTION")
        print("=" * 60)

        if "listed_in" not in self.df.columns:
            print("Column 'listed_in' was not found.")
            return None

        # Remove missing values.
        genres = self.df["listed_in"].dropna()

        # Split multiple genres and flatten the result.
        genre_series = (
            genres
            .str.split(",")
            .explode()
            .str.strip()
        )

        # Count genres.
        genre_counts = genre_series.value_counts()

        print(genre_counts)

        return genre_counts

    # ========================================================
    # 10. COUNTRY DISTRIBUTION
    # ========================================================

    def country_distribution(self):
        """
        Calculate the frequency of production countries.

        Because a Netflix title may have multiple countries,
        the country field is split and exploded before counting.

        Returns
        -------
        pandas.Series
            Country frequencies sorted from highest to lowest.
        """

        print("\n" + "=" * 60)
        print("COUNTRY DISTRIBUTION")
        print("=" * 60)

        if "country" not in self.df.columns:
            print("Column 'country' was not found.")
            return None

        countries = self.df["country"].dropna()

        country_series = (
            countries
            .str.split(",")
            .explode()
            .str.strip()
        )

        country_counts = country_series.value_counts()

        print(country_counts)

        return country_counts

    # ========================================================
    # 11. NUMERICAL CORRELATION
    # ========================================================

    def correlation_matrix(self):
        """
        Calculate the Pearson correlation matrix for numerical
        variables in the dataset.

        Correlation coefficients range from -1 to +1.

            +1  = Perfect positive relationship
             0  = No linear relationship
            -1  = Perfect negative relationship

        Important:
            Correlation does not imply causation.

        Returns
        -------
        pandas.DataFrame
            Pearson correlation matrix.
        """

        print("\n" + "=" * 60)
        print("NUMERICAL CORRELATION MATRIX")
        print("=" * 60)

        # Select only numerical columns.
        numerical_data = self.df.select_dtypes(
            include=np.number
        )

        if numerical_data.empty:
            print("No numerical variables found.")
            return None

        correlation = numerical_data.corr(
            method="pearson"
        )

        print(correlation.round(3))

        return correlation

    # ========================================================
    # 12. CROSS-TABULATION
    # ========================================================

    def cross_tabulation(self, variable_1, variable_2):
        """
        Create a contingency table between two categorical
        variables.

        Parameters
        ----------
        variable_1 : str
            Name of the first categorical variable.

        variable_2 : str
            Name of the second categorical variable.

        Returns
        -------
        pandas.DataFrame
            Contingency table.

        Example
        -------
        >>> eda.cross_tabulation("type", "rating")
        """

        print("\n" + "=" * 60)
        print(
            f"CROSS-TABULATION: "
            f"{variable_1} × {variable_2}"
        )
        print("=" * 60)

        # Check that variables exist.
        if variable_1 not in self.df.columns:
            raise ValueError(
                f"Column '{variable_1}' does not exist."
            )

        if variable_2 not in self.df.columns:
            raise ValueError(
                f"Column '{variable_2}' does not exist."
            )

        # Create contingency table.
        table = pd.crosstab(
            self.df[variable_1],
            self.df[variable_2]
        )

        print(table)

        return table

    # ========================================================
    # 13. CHI-SQUARE TEST
    # ========================================================

    def chi_square_test(self, variable_1, variable_2):
        """
        Perform a chi-square test of independence between
        two categorical variables.

        The test evaluates whether the two variables are
        statistically independent.

        Null hypothesis (H0):
            The variables are independent.

        Alternative hypothesis (H1):
            The variables are associated.

        Parameters
        ----------
        variable_1 : str
            First categorical variable.

        variable_2 : str
            Second categorical variable.

        Returns
        -------
        dict
            Chi-square statistic, p-value, degrees of freedom,
            and contingency table.

        Example
        -------
        >>> eda.chi_square_test("type", "rating")
        """

        print("\n" + "=" * 60)
        print(
            f"CHI-SQUARE TEST: "
            f"{variable_1} × {variable_2}"
        )
        print("=" * 60)

        # Validate columns.
        if variable_1 not in self.df.columns:
            raise ValueError(
                f"Column '{variable_1}' does not exist."
            )

        if variable_2 not in self.df.columns:
            raise ValueError(
                f"Column '{variable_2}' does not exist."
            )

        # Remove rows with missing values in either variable.
        data = self.df[
            [variable_1, variable_2]
        ].dropna()

        # Create contingency table.
        table = pd.crosstab(
            data[variable_1],
            data[variable_2]
        )

        # Perform chi-square test.
        chi2, p_value, degrees_of_freedom, expected = (
            chi2_contingency(table)
        )

        print(f"Chi-square statistic: {chi2:.4f}")
        print(f"p-value:              {p_value:.6f}")
        print(f"Degrees of freedom:   {degrees_of_freedom}")

        # Use the conventional alpha = 0.05 significance level.
        alpha = 0.05

        if p_value < alpha:
            print(
                "\nResult: Statistically significant association."
            )
            print(
                "The null hypothesis is rejected."
            )
        else:
            print(
                "\nResult: No statistically significant association."
            )
            print(
                "The null hypothesis is not rejected."
            )

        return {
            "chi_square": chi2,
            "p_value": p_value,
            "degrees_of_freedom": degrees_of_freedom,
            "contingency_table": table,
            "expected_frequencies": expected
        }

    # ========================================================
    # 14. CRAMÉR'S V
    # ========================================================

    def cramers_v(self, variable_1, variable_2):
        """
        Calculate Cramér's V to measure the strength of
        association between two categorical variables.

        Cramér's V ranges from:

            0 = No association

            1 = Perfect association

        Cramér's V is calculated from the chi-square statistic
        and adjusts for sample size and table dimensions.

        Parameters
        ----------
        variable_1 : str
            First categorical variable.

        variable_2 : str
            Second categorical variable.

        Returns
        -------
        float
            Cramér's V value.

        Example
        -------
        >>> eda.cramers_v("type", "rating")
        """

        print("\n" + "=" * 60)
        print(
            f"CRAMÉR'S V: "
            f"{variable_1} × {variable_2}"
        )
        print("=" * 60)

        # Validate columns.
        if variable_1 not in self.df.columns:
            raise ValueError(
                f"Column '{variable_1}' does not exist."
            )

        if variable_2 not in self.df.columns:
            raise ValueError(
                f"Column '{variable_2}' does not exist."
            )

        # Remove missing values.
        data = self.df[
            [variable_1, variable_2]
        ].dropna()

        # Generate contingency table.
        table = pd.crosstab(
            data[variable_1],
            data[variable_2]
        )

        # Calculate chi-square statistic.
        chi2, p_value, degrees_of_freedom, expected = (
            chi2_contingency(table)
        )

        # Number of observations.
        n = table.sum().sum()

        # Number of rows and columns.
        rows, columns = table.shape

        # Calculate Cramér's V.
        denominator = n * min(
            rows - 1,
            columns - 1
        )

        if denominator == 0:
            cramers_v_value = np.nan
        else:
            cramers_v_value = np.sqrt(
                chi2 / denominator
            )

        print(
            f"Cramér's V: {cramers_v_value:.4f}"
        )

        # Provide a basic interpretation.
        if pd.isna(cramers_v_value):
            interpretation = (
                "Cramér's V could not be calculated."
            )
        elif cramers_v_value < 0.10:
            interpretation = "Very weak association."
        elif cramers_v_value < 0.20:
            interpretation = "Weak association."
        elif cramers_v_value < 0.40:
            interpretation = "Moderate association."
        elif cramers_v_value < 0.60:
            interpretation = "Relatively strong association."
        else:
            interpretation = "Strong association."

        print(
            f"Interpretation: {interpretation}"
        )

        return cramers_v_value

    # ========================================================
    # 15. FULL EDA REPORT
    # ========================================================

    def full_eda_report(self):
        """
        Run the main exploratory analysis methods.

        This method provides a convenient way to execute
        several EDA procedures in sequence.

        The report includes:
            - Dataset overview
            - Numerical statistics
            - Categorical statistics
            - Location statistics
            - Variance statistics
            - Content type distribution
            - Rating distribution
            - Genre distribution
            - Country distribution
            - Correlation matrix

        Returns
        -------
        dict
            A dictionary containing the main analysis results.
        """

        print("\n")
        print("=" * 70)
        print("FULL NETFLIX EXPLORATORY DATA ANALYSIS REPORT")
        print("=" * 70)

        results = {}

        # Dataset overview
        results["overview"] = (
            self.dataset_overview()
        )

        # Numerical statistics
        results["numerical_summary"] = (
            self.numerical_summary()
        )

        # Categorical statistics
        results["categorical_summary"] = (
            self.categorical_summary()
        )

        # Location statistics
        results["location"] = (
            self.location_statistics()
        )

        # Variance statistics
        results["variance"] = (
            self.variance_statistics()
        )

        # Content type
        results["content_type"] = (
            self.content_type_distribution()
        )

        # Ratings
        results["ratings"] = (
            self.rating_distribution()
        )

        # Genres
        results["genres"] = (
            self.genre_distribution()
        )

        # Countries
        results["countries"] = (
            self.country_distribution()
        )

        # Correlation
        results["correlation"] = (
            self.correlation_matrix()
        )

        print("\n")
        print("=" * 70)
        print("EDA REPORT COMPLETE")
        print("=" * 70)

        return results
    
    
    def calculate_descriptive_statistics(self):
        """
        Calculate descriptive statistics for the main numerical variables
        in the Netflix dataset.
    
        This method calculates measures of location and variance, including:
            - Mean
            - Median
            - Minimum
            - Maximum
            - Standard deviation
            - Variance
            - Interquartile range (IQR)
    
        The analysis is performed for:
            - Release year
            - Movie duration
            - Number of TV show seasons
            - Number of titles added per year
    
        Returns
        -------
        dict
            A dictionary containing pandas Series with the descriptive
            statistics for each analysed variable.
        """
    
        print("\n" + "=" * 70)
        print("DESCRIPTIVE STATISTICAL ANALYSIS")
        print("=" * 70)
    
        # --------------------------------------------------------
        # CREATE A DICTIONARY TO STORE THE RESULTS
        # --------------------------------------------------------
    
        statistics = {}
    
        # --------------------------------------------------------
        # DEFINE A HELPER FUNCTION FOR CALCULATING STATISTICS
        # --------------------------------------------------------
    
        def calculate_statistics(series):
            """
            Calculate the main descriptive statistics for a numerical
            pandas Series.
    
            Parameters
            ----------
            series : pandas.Series
                Numerical variable to analyse.
    
            Returns
            -------
            pandas.Series
                Descriptive statistics for the variable.
            """
    
            # Remove missing values before calculating statistics.
            clean_series = series.dropna()
    
            # Calculate the first quartile (Q1).
            q1 = clean_series.quantile(0.25)
    
            # Calculate the third quartile (Q3).
            q3 = clean_series.quantile(0.75)
    
            # Calculate the interquartile range.
            iqr = q3 - q1
    
            # Return all relevant descriptive statistics.
            return pd.Series({
                "Count": clean_series.count(),
                "Mean": clean_series.mean(),
                "Median": clean_series.median(),
                "Minimum": clean_series.min(),
                "Maximum": clean_series.max(),
                "Standard Deviation": clean_series.std(),
                "Variance": clean_series.var(),
                "Q1": q1,
                "Q3": q3,
                "IQR": iqr
            })
    
        # --------------------------------------------------------
        # RELEASE YEAR
        # --------------------------------------------------------
    
        if "release_year" in self.df.columns:
    
            statistics["Release Year"] = calculate_statistics(
                self.df["release_year"]
            )
    
        # --------------------------------------------------------
        # MOVIE DURATION
        # --------------------------------------------------------
    
        # Only analyse movie duration if the column exists.
        if "movie_duration" in self.df.columns:
    
            # Select only valid movie duration values.
            movie_duration = self.df[
                self.df["type"] == "Movie"
            ]["movie_duration"]
    
            # Calculate descriptive statistics.
            statistics["Movie Duration (minutes)"] = calculate_statistics(
                movie_duration
            )
    
        # --------------------------------------------------------
        # TV SHOW NUMBER OF SEASONS
        # --------------------------------------------------------
    
        if "tv_show_seasons" in self.df.columns:
    
            # Select only valid TV show season values.
            tv_seasons = self.df[
                self.df["type"] == "TV Show"
            ]["tv_show_seasons"]
    
            # Calculate descriptive statistics.
            statistics["TV Show Seasons"] = calculate_statistics(
                tv_seasons
            )
    
        # --------------------------------------------------------
        # NUMBER OF TITLES ADDED PER YEAR
        # --------------------------------------------------------
    
        if "year_added" in self.df.columns:
    
            # Count the number of titles added in each year.
            yearly_additions = (
                self.df["year_added"]
                .value_counts()
                .sort_index()
            )
    
            # Calculate descriptive statistics for annual additions.
            statistics["Annual Content Additions"] = calculate_statistics(
                yearly_additions
            )
    
        # --------------------------------------------------------
        # DISPLAY RESULTS
        # --------------------------------------------------------
    
        for variable_name, results in statistics.items():
    
            print("\n")
            print("-" * 70)
            print(variable_name)
            print("-" * 70)
    
            # Display the results rounded to two decimal places.
            print(
                results.round(2).to_string()
            )
    
        # --------------------------------------------------------
        # RETURN RESULTS
        # --------------------------------------------------------
    
        return statistics

