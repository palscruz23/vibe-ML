import streamlit as st
import pandas as pd
import numpy as np
from ydata_profiling import ProfileReport
from streamlit_pandas_profiling import st_profile_report
from barfi import st_barfi, Block
import pickle
import io
from pycaret.classification import *
from pycaret.regression import *
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="No-Code ML Pipeline",
    page_icon="🤖",
    layout="wide"
)

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None
if 'profile_report' not in st.session_state:
    st.session_state.profile_report = None
if 'best_model' not in st.session_state:
    st.session_state.best_model = None
if 'ml_results' not in st.session_state:
    st.session_state.ml_results = None

# Title and description
st.title("🤖 No-Code ML Pipeline")
st.markdown("""
**Welcome to the No-Code ML Pipeline!** This tool helps you:
1. 📁 Upload your data
2. 🔍 Perform Exploratory Data Analysis (EDA)
3. 🛠️ Process and clean your data
4. 🎯 Train and compare ML models
5. 📊 Evaluate and download the best model

*No programming knowledge required!*
""")

# Sidebar for workflow selection
with st.sidebar:
    st.header("📋 Workflow Steps")
    workflow_step = st.radio(
        "Select a step:",
        ["1️⃣ Upload Data", "2️⃣ Data Processing", "3️⃣ EDA Analysis", "4️⃣ ML Training", "5️⃣ Results & Download"]
    )

    st.markdown("---")
    st.info("💡 **Tip**: Follow the steps in order for the best experience!")

# Step 1: Upload Data
if workflow_step == "1️⃣ Upload Data":
    st.header("📁 Step 1: Upload Your Data")

    st.markdown("""
    ### Supported File Formats:
    - CSV (.csv)
    - Excel (.xlsx, .xls)

    ### Data Requirements:
    - First row should contain column names
    - Data should be structured in rows and columns
    """)

    uploaded_file = st.file_uploader("Choose a file", type=['csv', 'xlsx', 'xls'])

    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)

            st.session_state.data = df
            st.session_state.processed_data = df.copy()

            st.success(f"✅ File uploaded successfully! Shape: {df.shape[0]} rows × {df.shape[1]} columns")

            st.subheader("📊 Data Preview")
            st.dataframe(df.head(10))

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Rows", df.shape[0])
            with col2:
                st.metric("Total Columns", df.shape[1])
            with col3:
                st.metric("Missing Values", df.isnull().sum().sum())

            st.subheader("📋 Column Information")
            col_info = pd.DataFrame({
                'Column': df.columns,
                'Type': df.dtypes.values,
                'Non-Null Count': df.count().values,
                'Null Count': df.isnull().sum().values
            })
            st.dataframe(col_info)

        except Exception as e:
            st.error(f"❌ Error loading file: {str(e)}")

# Step 2: Data Processing
elif workflow_step == "2️⃣ Data Processing":
    st.header("🛠️ Step 2: Data Processing")

    if st.session_state.data is None:
        st.warning("⚠️ Please upload data first!")
    else:
        df = st.session_state.processed_data.copy()

        st.markdown("### Select data processing operations:")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("🧹 Cleaning Operations")

            remove_duplicates = st.checkbox("Remove duplicate rows")
            if remove_duplicates:
                before = len(df)
                df = df.drop_duplicates()
                after = len(df)
                st.info(f"Removed {before - after} duplicate rows")

            handle_missing = st.selectbox(
                "Handle missing values:",
                ["None", "Drop rows with missing values", "Fill with mean (numeric)", "Fill with median (numeric)", "Fill with mode (categorical)"]
            )

            if handle_missing == "Drop rows with missing values":
                before = len(df)
                df = df.dropna()
                after = len(df)
                st.info(f"Removed {before - after} rows with missing values")

            elif handle_missing == "Fill with mean (numeric)":
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
                st.info(f"Filled missing values in {len(numeric_cols)} numeric columns with mean")

            elif handle_missing == "Fill with median (numeric)":
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
                st.info(f"Filled missing values in {len(numeric_cols)} numeric columns with median")

            elif handle_missing == "Fill with mode (categorical)":
                categorical_cols = df.select_dtypes(include=['object']).columns
                for col in categorical_cols:
                    if not df[col].mode().empty:
                        df[col] = df[col].fillna(df[col].mode()[0])
                st.info(f"Filled missing values in {len(categorical_cols)} categorical columns with mode")

        with col2:
            st.subheader("🔧 Feature Engineering")

            remove_cols = st.multiselect("Remove columns:", df.columns.tolist())
            if remove_cols:
                df = df.drop(columns=remove_cols)
                st.info(f"Removed {len(remove_cols)} columns")

            st.markdown("**Encode categorical variables:**")
            categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

            if categorical_cols:
                encoding_method = st.selectbox(
                    "Encoding method:",
                    ["None", "Label Encoding", "One-Hot Encoding"]
                )

                if encoding_method == "Label Encoding":
                    from sklearn.preprocessing import LabelEncoder
                    le = LabelEncoder()
                    for col in categorical_cols:
                        df[col] = le.fit_transform(df[col].astype(str))
                    st.info(f"Applied label encoding to {len(categorical_cols)} columns")

                elif encoding_method == "One-Hot Encoding":
                    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
                    st.info(f"Applied one-hot encoding to {len(categorical_cols)} columns")

        if st.button("✅ Apply Processing", type="primary"):
            st.session_state.processed_data = df
            st.success("✅ Data processing applied successfully!")
            st.balloons()

        st.subheader("📊 Processed Data Preview")
        st.dataframe(df.head(10))

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Rows", df.shape[0])
        with col2:
            st.metric("Columns", df.shape[1])
        with col3:
            st.metric("Missing Values", df.isnull().sum().sum())

# Step 3: EDA Analysis
elif workflow_step == "3️⃣ EDA Analysis":
    st.header("🔍 Step 3: Exploratory Data Analysis")

    if st.session_state.processed_data is None:
        st.warning("⚠️ Please upload and process data first!")
    else:
        df = st.session_state.processed_data

        st.markdown("""
        ### 📊 YData Profiling Report
        This comprehensive report includes:
        - Dataset overview and statistics
        - Variable distributions
        - Correlations
        - Missing values analysis
        - Duplicate rows detection
        """)

        if st.button("🔍 Generate EDA Report", type="primary"):
            with st.spinner("Generating comprehensive EDA report... This may take a moment."):
                try:
                    profile = ProfileReport(df, explorative=True, title="Data Profiling Report")
                    st.session_state.profile_report = profile
                    st.success("✅ EDA Report generated successfully!")
                except Exception as e:
                    st.error(f"❌ Error generating report: {str(e)}")

        if st.session_state.profile_report is not None:
            st_profile_report(st.session_state.profile_report)

            st.markdown("---")
            st.subheader("💾 Download Report")

            html_report = st.session_state.profile_report.to_html()
            st.download_button(
                label="📥 Download HTML Report",
                data=html_report,
                file_name="eda_report.html",
                mime="text/html"
            )

# Step 4: ML Training
elif workflow_step == "4️⃣ ML Training":
    st.header("🎯 Step 4: ML Model Training")

    if st.session_state.processed_data is None:
        st.warning("⚠️ Please upload and process data first!")
    else:
        df = st.session_state.processed_data

        st.markdown("""
        ### 🤖 Automated Machine Learning with PyCaret

        PyCaret will automatically:
        - Compare multiple algorithms
        - Perform cross-validation
        - Tune hyperparameters
        - Select the best model
        """)

        col1, col2 = st.columns(2)

        with col1:
            problem_type = st.selectbox(
                "Select problem type:",
                ["Classification", "Regression"],
                help="Classification: Predict categories (e.g., Yes/No, Cat/Dog)\nRegression: Predict numbers (e.g., price, temperature)"
            )

        with col2:
            target_column = st.selectbox(
                "Select target column:",
                df.columns.tolist(),
                help="The column you want to predict"
            )

        st.markdown("### ⚙️ Training Options")

        col1, col2 = st.columns(2)
        with col1:
            train_size = st.slider("Training data percentage:", 50, 90, 80, 5)
        with col2:
            fold_number = st.slider("Cross-validation folds:", 2, 10, 5)

        include_models = st.multiselect(
            "Include specific models (leave empty for all):",
            ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost", "LightGBM",
             "AdaBoost", "K Neighbors", "Naive Bayes", "SVM", "Extra Trees"],
            help="Select specific models to compare, or leave empty to compare all available models"
        )

        model_map = {
            "Logistic Regression": "lr",
            "Decision Tree": "dt",
            "Random Forest": "rf",
            "XGBoost": "xgboost",
            "LightGBM": "lightgbm",
            "AdaBoost": "ada",
            "K Neighbors": "knn",
            "Naive Bayes": "nb",
            "SVM": "svm",
            "Extra Trees": "et"
        }

        if st.button("🚀 Start Training", type="primary"):
            try:
                with st.spinner("Training models... This may take several minutes."):

                    st.info("🔧 Setting up ML environment...")

                    if problem_type == "Classification":
                        setup(data=df, target=target_column,
                              train_size=train_size/100,
                              fold=fold_number,
                              session_id=123,
                              verbose=False)
                    else:
                        from pycaret.regression import setup as reg_setup
                        reg_setup(data=df, target=target_column,
                                 train_size=train_size/100,
                                 fold=fold_number,
                                 session_id=123,
                                 verbose=False)

                    st.info("📊 Comparing models...")

                    include_list = [model_map[m] for m in include_models] if include_models else None

                    if problem_type == "Classification":
                        best = compare_models(include=include_list, verbose=False)
                        results = pull()
                    else:
                        from pycaret.regression import compare_models as reg_compare
                        best = reg_compare(include=include_list, verbose=False)
                        results = pull()

                    st.session_state.best_model = best
                    st.session_state.ml_results = results

                    st.success("✅ Training completed successfully!")
                    st.balloons()

            except Exception as e:
                st.error(f"❌ Error during training: {str(e)}")

        if st.session_state.ml_results is not None:
            st.markdown("---")
            st.subheader("📊 Model Comparison Results")

            results_df = st.session_state.ml_results
            st.dataframe(results_df.style.highlight_max(axis=0, color='lightgreen'))

            st.markdown("### 🏆 Best Model")
            st.info(f"**{str(st.session_state.best_model).split('(')[0]}**")

            fig = px.bar(
                results_df.head(10),
                x=results_df.index[:10],
                y=results_df.columns[0],
                title=f"Top 10 Models by {results_df.columns[0]}",
                labels={'x': 'Model', 'y': results_df.columns[0]}
            )
            st.plotly_chart(fig, use_container_width=True)

# Step 5: Results & Download
elif workflow_step == "5️⃣ Results & Download":
    st.header("📊 Step 5: Results & Model Download")

    if st.session_state.best_model is None:
        st.warning("⚠️ Please train a model first!")
    else:
        st.success("✅ Model ready for download!")

        st.markdown("### 🏆 Best Model Information")
        st.info(f"**Model Type:** {str(st.session_state.best_model).split('(')[0]}")

        if st.session_state.ml_results is not None:
            st.markdown("### 📈 Performance Metrics")
            st.dataframe(st.session_state.ml_results.head(1))

        st.markdown("### 💾 Download Model")

        model_bytes = pickle.dumps(st.session_state.best_model)

        st.download_button(
            label="📥 Download Trained Model (.pkl)",
            data=model_bytes,
            file_name="best_model.pkl",
            mime="application/octet-stream",
            help="Download the trained model for use in your applications"
        )

        st.markdown("""
        ### 📝 How to use the downloaded model:

        ```python
        import pickle
        import pandas as pd

        # Load the model
        with open('best_model.pkl', 'rb') as f:
            model = pickle.load(f)

        # Make predictions
        predictions = model.predict(your_data)
        ```
        """)

        st.markdown("---")
        st.success("🎉 Congratulations! You've completed the ML pipeline!")

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit, YData-Profiling, and PyCaret")
