import streamlit as st
import pandas as pd
import numpy as np
from ydata_profiling import ProfileReport
from streamlit_pandas_profiling import st_profile_report
from barfi import st_barfi, Block
import pickle
import io
from barfi_nodes import get_all_nodes

# Page configuration
st.set_page_config(
    page_title="No-Code ML Pipeline with Visual Workflow",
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
if 'workflow_mode' not in st.session_state:
    st.session_state.workflow_mode = 'guided'

# Title and description
st.title("🤖 No-Code ML Pipeline with Visual Workflow")
st.markdown("""
**Welcome!** Choose your experience level:
- **🎯 Guided Mode**: Step-by-step wizard (recommended for beginners)
- **🔧 Visual Workflow**: Drag-and-drop workflow builder (for advanced users)
""")

# Mode selection
mode = st.radio(
    "Select Mode:",
    ["🎯 Guided Mode", "🔧 Visual Workflow"],
    horizontal=True
)

st.session_state.workflow_mode = 'guided' if mode == "🎯 Guided Mode" else 'visual'

st.markdown("---")

# GUIDED MODE
if st.session_state.workflow_mode == 'guided':

    # Sidebar for workflow selection
    with st.sidebar:
        st.header("📋 Workflow Steps")
        workflow_step = st.radio(
            "Select a step:",
            ["1️⃣ Upload Data", "2️⃣ Data Processing", "3️⃣ EDA Analysis", "4️⃣ ML Training", "5️⃣ Results & Download"]
        )

        st.markdown("---")
        st.info("💡 **Tip**: Follow the steps in order for the best experience!")

        if st.session_state.data is not None:
            st.success("✅ Data loaded")
        if st.session_state.processed_data is not None:
            st.success("✅ Data processed")
        if st.session_state.profile_report is not None:
            st.success("✅ EDA complete")
        if st.session_state.best_model is not None:
            st.success("✅ Model trained")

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

        ### 📚 Example Use Cases:
        - **Classification**: Predict customer churn, spam detection, disease diagnosis
        - **Regression**: Predict house prices, sales forecasting, temperature prediction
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

            st.markdown("""
            ### Why Data Processing?
            - **Clean data** = Better model performance
            - Remove errors and inconsistencies
            - Prepare data for machine learning
            """)

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("🧹 Cleaning Operations")

                remove_duplicates = st.checkbox("Remove duplicate rows",
                    help="Remove rows that are exactly the same")
                if remove_duplicates:
                    before = len(df)
                    df = df.drop_duplicates()
                    after = len(df)
                    if before - after > 0:
                        st.info(f"Removed {before - after} duplicate rows")

                handle_missing = st.selectbox(
                    "Handle missing values:",
                    ["None", "Drop rows with missing values", "Fill with mean (numeric)",
                     "Fill with median (numeric)", "Fill with mode (categorical)"],
                    help="""
                    - Drop: Remove rows with missing values
                    - Mean: Replace with average (for numbers)
                    - Median: Replace with middle value (for numbers)
                    - Mode: Replace with most common value
                    """
                )

                if handle_missing == "Drop rows with missing values":
                    before = len(df)
                    df = df.dropna()
                    after = len(df)
                    if before - after > 0:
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
                    for col in df.columns:
                        if not df[col].mode().empty:
                            df[col] = df[col].fillna(df[col].mode()[0])
                    st.info(f"Filled missing values with mode")

            with col2:
                st.subheader("🔧 Feature Engineering")

                remove_cols = st.multiselect(
                    "Remove columns:",
                    df.columns.tolist(),
                    help="Remove columns that aren't useful for prediction"
                )
                if remove_cols:
                    df = df.drop(columns=remove_cols)
                    st.info(f"Removed {len(remove_cols)} columns")

                st.markdown("**Encode categorical variables:**")
                st.caption("Convert text/categories to numbers so ML algorithms can use them")

                categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

                if categorical_cols:
                    st.info(f"Found {len(categorical_cols)} text columns: {', '.join(categorical_cols[:5])}")

                    encoding_method = st.selectbox(
                        "Encoding method:",
                        ["None", "Label Encoding", "One-Hot Encoding"],
                        help="""
                        - Label Encoding: Convert to numbers (0, 1, 2...)
                        - One-Hot Encoding: Create separate columns for each category
                        """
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
                else:
                    st.success("No text columns found - data is ready!")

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
            ### 📊 What is EDA?
            **Exploratory Data Analysis** helps you understand your data before training models:
            - See patterns and trends
            - Identify relationships between variables
            - Detect outliers and anomalies
            - Understand data distributions

            ### YData Profiling Report includes:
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

            **What happens during training:**
            1. **Compare algorithms**: Test multiple ML models automatically
            2. **Cross-validation**: Ensure models work well on unseen data
            3. **Hyperparameter tuning**: Optimize model settings
            4. **Select best model**: Choose the top-performing algorithm

            **No coding required!** Just select your settings below.
            """)

            col1, col2 = st.columns(2)

            with col1:
                problem_type = st.selectbox(
                    "📊 What do you want to predict?",
                    ["Classification", "Regression"],
                    help="""
                    **Classification**: Predict categories
                    - Examples: Yes/No, Cat/Dog/Bird, High/Medium/Low
                    - Use when: Your target is a category or label

                    **Regression**: Predict numbers
                    - Examples: Price, Temperature, Age
                    - Use when: Your target is a continuous number
                    """
                )

                st.info(
                    "📌 **Classification** = Categories (e.g., Spam/Not Spam)\n\n"
                    "📌 **Regression** = Numbers (e.g., House Price)"
                )

            with col2:
                target_column = st.selectbox(
                    "🎯 What do you want to predict? (Target column)",
                    df.columns.tolist(),
                    help="Select the column that contains the values you want to predict"
                )

                if target_column:
                    unique_values = df[target_column].nunique()
                    st.caption(f"This column has {unique_values} unique values")

                    if unique_values < 10:
                        st.success(f"✅ Good for Classification (few unique values)")
                    elif unique_values > 50:
                        st.success(f"✅ Good for Regression (many unique values)")

            st.markdown("### ⚙️ Training Settings")

            col1, col2, col3 = st.columns(3)
            with col1:
                train_size = st.slider(
                    "Training data %:",
                    50, 90, 80, 5,
                    help="Percentage of data used for training. The rest is used for testing."
                )
                st.caption(f"{train_size}% training, {100-train_size}% testing")

            with col2:
                fold_number = st.slider(
                    "Cross-validation folds:",
                    2, 10, 5,
                    help="Higher = more accurate but slower. 5 is a good default."
                )

            with col3:
                n_models = st.slider(
                    "Number of models to compare:",
                    3, 15, 10,
                    help="How many different algorithms to test and compare"
                )

            st.markdown("### 🔍 Advanced Options (Optional)")

            with st.expander("Select Specific Models"):
                st.markdown("Leave empty to compare all available models (recommended for beginners)")

                if problem_type == "Classification":
                    model_options = ["Logistic Regression", "Decision Tree", "Random Forest",
                                   "XGBoost", "LightGBM", "AdaBoost", "K Neighbors",
                                   "Naive Bayes", "SVM", "Extra Trees"]
                else:
                    model_options = ["Linear Regression", "Decision Tree", "Random Forest",
                                   "XGBoost", "LightGBM", "AdaBoost", "K Neighbors",
                                   "SVM", "Extra Trees"]

                include_models = st.multiselect(
                    "Select models:",
                    model_options,
                    help="Choose specific models or leave empty for all"
                )

            model_map_classification = {
                "Logistic Regression": "lr", "Decision Tree": "dt", "Random Forest": "rf",
                "XGBoost": "xgboost", "LightGBM": "lightgbm", "AdaBoost": "ada",
                "K Neighbors": "knn", "Naive Bayes": "nb", "SVM": "svm", "Extra Trees": "et"
            }

            model_map_regression = {
                "Linear Regression": "lr", "Decision Tree": "dt", "Random Forest": "rf",
                "XGBoost": "xgboost", "LightGBM": "lightgbm", "AdaBoost": "ada",
                "K Neighbors": "knn", "SVM": "svm", "Extra Trees": "et"
            }

            if st.button("🚀 Start Training", type="primary"):
                try:
                    with st.spinner("🔧 Setting up ML environment..."):
                        st.info("This may take a few minutes. Please wait...")

                        progress_bar = st.progress(0)
                        status_text = st.empty()

                        status_text.text("🔧 Initializing ML pipeline...")
                        progress_bar.progress(20)

                        if problem_type == "Classification":
                            from pycaret.classification import setup, compare_models, pull
                            setup(data=df, target=target_column,
                                  train_size=train_size/100,
                                  fold=fold_number,
                                  session_id=123,
                                  verbose=False,
                                  html=False)
                        else:
                            from pycaret.regression import setup, compare_models, pull
                            setup(data=df, target=target_column,
                                  train_size=train_size/100,
                                  fold=fold_number,
                                  session_id=123,
                                  verbose=False,
                                  html=False)

                        status_text.text("📊 Comparing models... (this is the longest step)")
                        progress_bar.progress(40)

                        model_map = model_map_classification if problem_type == "Classification" else model_map_regression
                        include_list = [model_map[m] for m in include_models] if include_models else None

                        best = compare_models(include=include_list, n_select=1, verbose=False)
                        results = pull()

                        progress_bar.progress(90)
                        status_text.text("✅ Finalizing results...")

                        st.session_state.best_model = best
                        st.session_state.ml_results = results

                        progress_bar.progress(100)
                        status_text.text("✅ Training completed!")

                        st.success("✅ Training completed successfully!")
                        st.balloons()

                except Exception as e:
                    st.error(f"❌ Error during training: {str(e)}")
                    st.info("💡 Try: 1) Ensure target column is correct, 2) Remove non-numeric columns, 3) Handle missing values")

            if st.session_state.ml_results is not None:
                st.markdown("---")
                st.subheader("📊 Model Comparison Results")

                st.markdown("""
                ### 📖 How to read these results:
                - **Higher is better** for most metrics (accuracy, R2, etc.)
                - **Lower is better** for error metrics (MAE, RMSE, etc.)
                - The **top model** is automatically selected as the best
                """)

                results_df = st.session_state.ml_results
                st.dataframe(results_df.style.highlight_max(axis=0, color='lightgreen'))

                st.markdown("### 🏆 Best Model")
                best_model_name = str(st.session_state.best_model).split('(')[0]
                st.success(f"**Winner: {best_model_name}**")

                import plotly.express as px
                fig = px.bar(
                    results_df.head(n_models),
                    x=results_df.index[:n_models],
                    y=results_df.columns[0],
                    title=f"Top {min(n_models, len(results_df))} Models Comparison",
                    labels={'x': 'Model', 'y': results_df.columns[0]},
                    color=results_df.columns[0],
                    color_continuous_scale='Viridis'
                )
                st.plotly_chart(fig, use_container_width=True)

                st.info("💡 **Next Step**: Go to 'Results & Download' to save your model!")

    # Step 5: Results & Download
    elif workflow_step == "5️⃣ Results & Download":
        st.header("📊 Step 5: Results & Model Download")

        if st.session_state.best_model is None:
            st.warning("⚠️ Please train a model first!")
        else:
            st.success("🎉 Congratulations! Your model is ready!")

            st.markdown("### 🏆 Best Model Information")
            best_model_name = str(st.session_state.best_model).split('(')[0]
            st.info(f"**Model Type:** {best_model_name}")

            if st.session_state.ml_results is not None:
                st.markdown("### 📈 Performance Metrics")
                st.dataframe(st.session_state.ml_results.head(1))

                st.markdown("""
                ### 📊 What do these metrics mean?

                **For Classification:**
                - **Accuracy**: % of correct predictions (higher is better)
                - **Precision**: How reliable are positive predictions
                - **Recall**: How many positives were found
                - **F1**: Balance between precision and recall

                **For Regression:**
                - **R2**: How well the model explains variance (closer to 1 is better)
                - **MAE**: Average error in predictions (lower is better)
                - **RMSE**: Penalizes large errors more (lower is better)
                """)

            st.markdown("### 💾 Download Your Model")

            model_bytes = pickle.dumps(st.session_state.best_model)

            col1, col2 = st.columns(2)

            with col1:
                st.download_button(
                    label="📥 Download Trained Model (.pkl)",
                    data=model_bytes,
                    file_name="best_model.pkl",
                    mime="application/octet-stream",
                    help="Download your trained model to use in Python applications"
                )

            with col2:
                if st.session_state.ml_results is not None:
                    csv = st.session_state.ml_results.to_csv()
                    st.download_button(
                        label="📥 Download Results (CSV)",
                        data=csv,
                        file_name="model_comparison_results.csv",
                        mime="text/csv"
                    )

            st.markdown("### 📝 How to use your downloaded model:")

            st.code("""
# Install required packages first:
# pip install pycaret pandas

import pickle
import pandas as pd

# Load your model
with open('best_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Prepare your new data (must have same columns as training data)
new_data = pd.read_csv('new_data.csv')

# Make predictions
predictions = model.predict(new_data)

print(predictions)
            """, language='python')

            st.markdown("---")
            st.success("🎉 **Congratulations!** You've completed the ML pipeline!")

            st.markdown("""
            ### 🎓 What you've accomplished:
            1. ✅ Uploaded and explored your data
            2. ✅ Cleaned and processed the data
            3. ✅ Performed exploratory data analysis
            4. ✅ Trained and compared multiple ML models
            5. ✅ Downloaded the best model for use

            ### 🚀 Next Steps:
            - Use your model to make predictions on new data
            - Try different data preprocessing techniques
            - Experiment with other ML algorithms
            - Share your results with your team!
            """)

# VISUAL WORKFLOW MODE
else:
    st.header("🔧 Visual Workflow Builder")

    st.markdown("""
    ### 🎨 Build Your Custom ML Pipeline
    Drag and connect blocks to create your workflow:
    1. **Data Input** → Start with your data
    2. **Processing Blocks** → Clean and transform
    3. **EDA** → Analyze your data
    4. **Train Model** → Build ML models
    5. **Output** → Get results

    **Tip**: Connect blocks by dragging from output to input ports
    """)

    # File upload for visual mode
    with st.sidebar:
        st.header("📁 Upload Data")
        uploaded_file = st.file_uploader("Choose a file", type=['csv', 'xlsx', 'xls'])

        if uploaded_file is not None:
            try:
                if uploaded_file.name.endswith('.csv'):
                    df = pd.read_csv(uploaded_file)
                else:
                    df = pd.read_excel(uploaded_file)

                st.session_state.data = df
                st.success(f"✅ Loaded: {df.shape[0]}×{df.shape[1]}")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

        st.markdown("---")

        if st.session_state.data is not None:
            st.subheader("📊 Data Info")
            st.caption(f"Rows: {st.session_state.data.shape[0]}")
            st.caption(f"Columns: {st.session_state.data.shape[1]}")
            st.caption(f"Columns: {', '.join(st.session_state.data.columns[:3].tolist())}...")

        st.markdown("---")
        st.info("💡 **Tip**: Build your workflow by connecting nodes from left to right")

    # Create Barfi workflow
    try:
        compute_engine = st_barfi(base_blocks=get_all_nodes())

        if compute_engine:
            st.success("✅ Workflow executed!")

            if st.session_state.processed_data is not None:
                st.subheader("📊 Processed Data")
                st.dataframe(st.session_state.processed_data.head())

            if st.session_state.profile_report is not None:
                st.subheader("🔍 EDA Report")
                st_profile_report(st.session_state.profile_report)

            if st.session_state.best_model is not None:
                st.subheader("🎯 Model Results")
                st.dataframe(st.session_state.ml_results.head())

                model_bytes = pickle.dumps(st.session_state.best_model)
                st.download_button(
                    label="📥 Download Model",
                    data=model_bytes,
                    file_name="best_model.pkl",
                    mime="application/octet-stream"
                )

    except Exception as e:
        st.error(f"Error in workflow: {str(e)}")
        st.info("💡 Make sure to upload data first and connect nodes properly")

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit, YData-Profiling, PyCaret, and Barfi")
