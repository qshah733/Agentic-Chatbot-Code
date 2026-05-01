import streamlit as st
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder


def render_dashboard_tab(data):
    st.subheader("Comprehensive Data Analysis Dashboard")

    task = st.selectbox(
        "Choose a task:",
        ["Show Data", "Descriptive Statistics", "Visualizations", "Correlation Analysis", "Machine Learning"],
    )

    if task == "Show Data":
        st.write(data)

    elif task == "Descriptive Statistics":
        st.write(data.describe(include="all"))

    elif task == "Visualizations":
        plot_type = st.radio(
            "Select plot type:",
            ["Line Plot", "Bar Chart", "Histogram", "Box Plot", "Scatter Plot", "Heatmap", "Pie Chart", "3D Plot"],
            horizontal=True
        )

        columns = data.columns.tolist()
        numeric_columns = data.select_dtypes(include=np.number).columns.tolist()
        categorical_columns = data.select_dtypes(include=["object", "category"]).columns.tolist()

        if plot_type == "Line Plot":
            x_col = st.selectbox("X-Axis", columns)
            y_col = st.selectbox("Y-Axis", columns)
            fig = px.line(data, x=x_col, y=y_col)
            st.plotly_chart(fig, use_container_width=True)

        elif plot_type == "Bar Chart":
            x_col = st.selectbox("X-Axis", columns)
            fig = px.bar(data, x=x_col)
            st.plotly_chart(fig, use_container_width=True)

        elif plot_type == "Histogram":
            x_col = st.selectbox("Variable", columns)
            fig = px.histogram(data, x=x_col)
            st.plotly_chart(fig, use_container_width=True)

        elif plot_type == "Box Plot":
            y_col = st.selectbox("Variable", columns)
            fig = px.box(data, y=y_col)
            st.plotly_chart(fig, use_container_width=True)

        elif plot_type == "Scatter Plot":
            if not numeric_columns:
                st.error("No numeric columns available for scatter plot.")
                return
            x_col = st.selectbox("X-Axis", numeric_columns)
            y_col = st.selectbox("Y-Axis", numeric_columns)
            fig = px.scatter(data, x=x_col, y=y_col)
            st.plotly_chart(fig, use_container_width=True)

        elif plot_type == "Heatmap":
            if len(numeric_columns) > 1:
                fig = px.imshow(data[numeric_columns].corr())
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.error("Not enough numeric columns for heatmap.")

        elif plot_type == "Pie Chart":
            if categorical_columns:
                col = st.selectbox("Category", categorical_columns)
                fig = px.pie(data, names=col)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.error("No categorical data for a pie chart.")

        elif plot_type == "3D Plot":
            if len(numeric_columns) >= 3:
                x_col = st.selectbox("X-Axis", numeric_columns)
                y_col = st.selectbox("Y-Axis", numeric_columns)
                z_col = st.selectbox("Z-Axis", numeric_columns)
                fig = px.scatter_3d(data, x=x_col, y=y_col, z=z_col)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.error("Need at least 3 numeric columns for 3D plot.")

    elif task == "Correlation Analysis":
        if data.select_dtypes(include=[np.number]).empty:
            st.error("No numeric columns available for correlation matrix.")
        else:
            fig, ax = plt.subplots()
            sns.heatmap(data.select_dtypes(include=[np.number]).corr(), annot=True, cmap="coolwarm", ax=ax)
            st.pyplot(fig)

    elif task == "Machine Learning":
        st.subheader("Machine Learning (RandomForestClassifier)")
        target_col = st.selectbox("Select Target Column", data.columns)

        test_size = st.slider("Test Size", min_value=0.1, max_value=0.9, value=0.2, step=0.1)

        if st.button("Train Model"):
            X = data.drop(target_col, axis=1)
            y = data[target_col]

            # Encode categorical features
            if X.select_dtypes(include=["object"]).any().any():
                for column in X.columns:
                    if X[column].dtype == "object":
                        le = LabelEncoder()
                        X[column] = le.fit_transform(X[column].astype(str))

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            accuracy = accuracy_score(y_test, predictions)

            st.write("Accuracy:", accuracy)
            st.text("Classification Report:\n" + classification_report(y_test, predictions))
