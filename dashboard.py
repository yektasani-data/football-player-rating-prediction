import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import plotly.express as px

# 1. Page Configuration


st.set_page_config(
    page_title="Football Player Rating Prediction",
    page_icon="⚽",
    layout="wide"
)

# --------------------------------
# Dashboard Sidebar
# --------------------------------

st.sidebar.title("⚽ Football Analytics")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Project Overview",
        "Dataset Analysis",
        "Model Comparison",
        "Prediction Analysis",
        "Residual Analysis"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Football Player Rating Prediction "
    "using Machine Learning"
)


# 2. Load Data


BASE_DIR = Path(__file__).parent

model_results = pd.read_csv(
    BASE_DIR / "model_comparison.csv"
)

predictions = pd.read_csv(
    BASE_DIR / "final_predictions.csv"
)

# --------------------------------
# Load Processed Dataset


data_path = (
    BASE_DIR.parent
    / "Data"
    / "processed"
    / "football_player_rating_processed.csv"
)

df = pd.read_csv(data_path)


# --------------------------------
# Common Information
# --------------------------------

best_model = model_results.loc[
    model_results["R2"].idxmax()
]


# --------------------------------
# 3. Project Overview
# --------------------------------
if page == "Project Overview":

   st.title("⚽ Football Player Rating Prediction")

   st.markdown(
        "### Machine Learning Model Performance Dashboard"
    )

   st.markdown(
        "An analytical dashboard for evaluating machine learning "
        "models in football player rating prediction."
    )

   st.divider()

    # Project Introduction
   st.subheader("📌 Project Overview")

   st.markdown(
        """
        This project focuses on predicting football player ratings
        using match performance statistics and machine learning
        regression models.

        The dataset contains 173,587 records and 63 columns.
        Four regression models were evaluated to identify the
        best-performing model.
        """
    )

   st.divider()

   # Key Performance Indicators
   st.subheader("📊 Key Performance Indicators")
   col1, col2, col3, col4 = st.columns(4)

   col1.metric(
       "Total Predictions",
        f"{len(predictions):,}"
   )

   col2.metric(
       "Models Evaluated",
       len(model_results)
   )

   col3.metric(
       "Best Model",
        best_model["Model"]
   )

   col4.metric(
      "Best R² Score",
      f'{best_model["R2"]:.4f}'
   )

   st.divider()

   # Best Model Summary
   st.subheader("🏆 Best Model Performance")

   st.success(
       f"""
       {best_model["Model"]} achieved the best performance
       among the four evaluated regression models.

      - MAE: {best_model["MAE"]:.4f}
      - RMSE: {best_model["RMSE"]:.4f}
      - R² Score: {best_model["R2"]:.4f}
      """
      )

# --------------------------------
# 4. Dataset Analysis
# --------------------------------

elif page == "Dataset Analysis":
    st.title("📊 Dataset Analysis")

    st.markdown(
        "Explore the structure, quality, and rating distribution "
        "of the football player performance dataset."
    )

    st.divider()

    # Dataset Summary
    st.subheader("Dataset Overview")

    total_records = df.shape[0]
    total_columns = df.shape[1]
    missing_cells = df.isna().sum().sum()
    missing_percentage = (
        missing_cells / (total_records * total_columns)
    ) * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        f"{total_records:,}"
    )

    col2.metric(
        "Total Features",
        f"{total_columns}"
    )

    col3.metric(
        "Missing Cells",
        f"{missing_cells:,}"
    )

    col4.metric(
        "Missing Data",
        f"{missing_percentage:.2f}%"
    )

    st.divider()

    # Player Rating Distribution
    st.subheader("Player Rating Distribution")

    st.markdown(
        "This chart illustrates how player ratings are distributed "
        "across all match performances."
    )

    fig_rating = px.histogram(
        df,
        x="player_rating",
        nbins=50,
        title="Distribution of Player Ratings",
        labels={
            "player_rating": "Player Rating",
            "count": "Number of Records"
        },
        color_discrete_sequence=["#38BDF8"]
    )

    fig_rating.update_layout(
        template="plotly_dark",
        xaxis_title="Player Rating",
        yaxis_title="Number of Records",
        showlegend=False
    )

    st.plotly_chart(
        fig_rating,
        use_container_width=True
    )

    st.divider()

    # Dataset Information
    st.subheader("Dataset Information")

    info_col1, info_col2 = st.columns(2)

    with info_col1:

        st.markdown("Dataset Dimensions")

        st.write(f"- Number of rows: {total_records:,}")
        st.write(f"- Number of columns: {total_columns}")
        st.write("- Each row represents one player's performance in one match.")

    with info_col2:

        st.markdown("Data Quality")

        st.write(f"- Missing cells: {missing_cells:,}")
        st.write(f"- Missing data percentage: {missing_percentage:.2f}%")
        st.write("- Dataset used: Processed Football Player Rating Dataset")


# --------------------------------
# 5. Model Comparison
# --------------------------------

elif page == "Model Comparison":
    st.title("🏆 Model Performance Comparison")

    st.markdown(
        "Compare the predictive performance of four regression "
        "models using MAE, RMSE, and R² evaluation metrics."
    )

    st.divider()

    # Best Model
    best_model = model_results.loc[
        model_results["R2"].idxmax()
    ]

    st.subheader("Best Performing Model")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Best Model",
        best_model["Model"]
    )

    col2.metric(
        "MAE",
        f'{best_model["MAE"]:.4f}'
    )

    col3.metric(
        "R² Score",
        f'{best_model["R2"]:.4f}'
    )

    st.divider()

    # R2 Comparison
    st.subheader("R² Score Comparison")

    fig_r2 = px.bar(
        model_results,
        x="Model",
        y="R2",
        color="Model",
        text="R2",
        title="Model Performance Based on R²",
        color_discrete_sequence=px.colors.qualitative.Set2
    )

    fig_r2.update_traces(
        texttemplate="%{text:.4f}",
        textposition="outside"
    )

    fig_r2.update_layout(
        template="plotly_dark",
        showlegend=False,
        yaxis_title="R² Score",
        xaxis_title="Regression Models",
        yaxis_range=[
            0,
            min(1, model_results["R2"].max() + 0.15)
        ]
    )

    st.plotly_chart(
        fig_r2,
        use_container_width=True
    )

    st.divider()

    # Evaluation Metrics Table
    st.subheader("Model Evaluation Metrics")

    st.dataframe(
        model_results.style.format({
            "MAE": "{:.4f}",
            "RMSE": "{:.4f}",
            "R2": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Interpretation
    st.subheader("Performance Interpretation")

    st.markdown(
        f"""
        - MAE: {best_model["MAE"]:.4f}
        - RMSE: {best_model["RMSE"]:.4f}
        - R²: {best_model["R2"]:.4f}

        The {best_model["Model"]} model achieved the highest
        R² score among the evaluated models.

        Lower MAE and RMSE indicate smaller prediction errors,
        while a higher R² indicates that the model explains a
        larger proportion of the variance in player ratings.
        """
    )
    
    
    

# --------------------------------
# 6. Prediction Analysis
# --------------------------------

elif page == "Prediction Analysis":
    st.title("🎯 Prediction Analysis")

    st.markdown(
        "Evaluate how closely the predicted player ratings "
        "match the actual ratings."
    )

    st.divider()

    # Prediction Summary
    st.subheader("Prediction Overview")

    predictions["Absolute_Error"] = (
        predictions["Actual_Rating"] -
        predictions["Predicted_Rating"]
    ).abs()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Predictions",
        f"{len(predictions):,}"
    )

    col2.metric(
        "Mean Absolute Error",
        f'{predictions["Absolute_Error"].mean():.4f}'
    )

    col3.metric(
        "Mean Actual Rating",
        f'{predictions["Actual_Rating"].mean():.4f}'
    )

    st.divider()

    # Actual vs Predicted
    st.subheader("Actual vs Predicted Player Ratings")

    st.markdown(
        """
        Each point represents one player performance.
        The dashed diagonal line represents perfect predictions.
        Points closer to this line indicate more accurate predictions.
        """
    )

    fig_actual = px.scatter(
        predictions,
        x="Actual_Rating",
        y="Predicted_Rating",
        opacity=0.45,
        title="Actual vs Predicted Ratings",
        labels={
            "Actual_Rating": "Actual Rating",
            "Predicted_Rating": "Predicted Rating"
        },
        color_discrete_sequence=["#38BDF8"]
    )

    min_rating = min(
        predictions["Actual_Rating"].min(),
        predictions["Predicted_Rating"].min()
    )

    max_rating = max(
        predictions["Actual_Rating"].max(),
        predictions["Predicted_Rating"].max()
    )

    fig_actual.add_shape(
        type="line",
        x0=min_rating,
        y0=min_rating,
        x1=max_rating,
        y1=max_rating,
        line=dict(
            color="red",
            dash="dash",
            width=2
        )
    )

    fig_actual.update_layout(
        template="plotly_dark",
        xaxis_title="Actual Player Rating",
        yaxis_title="Predicted Player Rating"
    )

    st.plotly_chart(
        fig_actual,
        use_container_width=True
    )

    st.divider()

    # Prediction Error
    st.subheader("Prediction Error Analysis")

    st.markdown(
        """
        Absolute error measures the magnitude of the difference
        between actual and predicted ratings.
        """
    )

    fig_error = px.histogram(
        predictions,
        x="Absolute_Error",
        nbins=50,
        title="Distribution of Absolute Prediction Errors",
        labels={
            "Absolute_Error": "Absolute Prediction Error"
        },
        color_discrete_sequence=["#F59E0B"]
    )

    fig_error.update_layout(
        template="plotly_dark",
        xaxis_title="Absolute Prediction Error",
        yaxis_title="Number of Predictions"
    )

    st.plotly_chart(
        fig_error,
        use_container_width=True
    )

    

# --------------------------------
# 7. Residual Analysis
# --------------------------------

elif page == "Residual Analysis":
    st.title("📉 Residual Analysis")

    st.markdown(
        "Analyze the prediction errors to evaluate the behavior "
        "and reliability of the selected regression model."
    )

    st.divider()

    # Residual Statistics
    st.subheader("Residual Statistics")

    residual_mean = predictions["Residual"].mean()
    residual_std = predictions["Residual"].std()
    residual_median = predictions["Residual"].median()
    residual_mae = predictions["Residual"].abs().mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Mean Residual", f"{residual_mean:.4f}")
    col2.metric("Residual Std", f"{residual_std:.4f}")
    col3.metric("Median Residual", f"{residual_median:.4f}")
    col4.metric("Mean Absolute Error", f"{residual_mae:.4f}")

    st.divider()

    # Residual Distribution
    st.subheader("Distribution of Prediction Errors")

    st.markdown(
        """
        Residuals are calculated as:

        Residual = Actual Rating − Predicted Rating

        Positive residuals indicate underprediction, while
        negative residuals indicate overprediction.
        """
    )

    fig_residual = px.histogram(
        predictions,
        x="Residual",
        nbins=50,
        title="Residual Distribution",
        color_discrete_sequence=["#38BDF8"]
    )

    fig_residual.add_vline(
        x=0,
        line_dash="dash",
        line_color="red",
        annotation_text="Zero Error"
    )

    fig_residual.update_layout(
        template="plotly_dark",
        xaxis_title="Residual",
        yaxis_title="Number of Predictions"
    )

    st.plotly_chart(
        fig_residual,
        use_container_width=True
    )

    st.divider()

    # Residual Interpretation
    st.subheader("Residual Interpretation")

    if residual_mean > 0:
        interpretation = (
            "The positive mean residual indicates a slight "
            "tendency toward underprediction."
        )
    elif residual_mean < 0:
        interpretation = (
            "The negative mean residual indicates a slight "
            "tendency toward overprediction."
        )
    else:
        interpretation = (
            "The mean residual is zero, indicating no average "
            "prediction bias."
        )

    st.info(
        f"""
        {interpretation}

        The residual standard deviation is {residual_std:.4f},
        which describes the spread of prediction errors.
        """
    )


    