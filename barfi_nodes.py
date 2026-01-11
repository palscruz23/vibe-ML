from barfi import Block
import pandas as pd
import numpy as np
from ydata_profiling import ProfileReport
from sklearn.preprocessing import LabelEncoder
import streamlit as st

def create_data_input_node():
    """Node for data input"""
    data_input = Block(name='Data Input')
    data_input.add_output()

    def data_input_func(self):
        if st.session_state.get('data') is not None:
            self.set_interface(name='Output', value=st.session_state.data)

    data_input.add_compute(data_input_func)
    return data_input


def create_remove_duplicates_node():
    """Node for removing duplicate rows"""
    remove_dup = Block(name='Remove Duplicates')
    remove_dup.add_input()
    remove_dup.add_output()

    def remove_dup_func(self):
        data = self.get_interface(name='Input')
        if data is not None:
            cleaned_data = data.drop_duplicates()
            st.info(f"Removed {len(data) - len(cleaned_data)} duplicate rows")
            self.set_interface(name='Output', value=cleaned_data)

    remove_dup.add_compute(remove_dup_func)
    return remove_dup


def create_handle_missing_node():
    """Node for handling missing values"""
    handle_missing = Block(name='Handle Missing Values')
    handle_missing.add_input()
    handle_missing.add_output()
    handle_missing.add_option(name='method', type='select',
                               items=['Drop', 'Mean', 'Median', 'Mode'])

    def handle_missing_func(self):
        data = self.get_interface(name='Input')
        method = self.get_option(name='method')

        if data is not None:
            df = data.copy()

            if method == 'Drop':
                df = df.dropna()
            elif method == 'Mean':
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
            elif method == 'Median':
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
            elif method == 'Mode':
                for col in df.columns:
                    if not df[col].mode().empty:
                        df[col] = df[col].fillna(df[col].mode()[0])

            self.set_interface(name='Output', value=df)

    handle_missing.add_compute(handle_missing_func)
    return handle_missing


def create_encode_categorical_node():
    """Node for encoding categorical variables"""
    encode_cat = Block(name='Encode Categorical')
    encode_cat.add_input()
    encode_cat.add_output()
    encode_cat.add_option(name='method', type='select',
                          items=['Label Encoding', 'One-Hot Encoding'])

    def encode_cat_func(self):
        data = self.get_interface(name='Input')
        method = self.get_option(name='method')

        if data is not None:
            df = data.copy()
            categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

            if method == 'Label Encoding':
                le = LabelEncoder()
                for col in categorical_cols:
                    df[col] = le.fit_transform(df[col].astype(str))
            elif method == 'One-Hot Encoding':
                df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

            self.set_interface(name='Output', value=df)

    encode_cat.add_compute(encode_cat_func)
    return encode_cat


def create_eda_node():
    """Node for generating EDA report"""
    eda = Block(name='EDA Report')
    eda.add_input()
    eda.add_output()

    def eda_func(self):
        data = self.get_interface(name='Input')

        if data is not None:
            with st.spinner('Generating EDA report...'):
                profile = ProfileReport(data, explorative=True, minimal=True)
                st.session_state.profile_report = profile
                st.success("✅ EDA Report generated!")
            self.set_interface(name='Output', value=data)

    eda.add_compute(eda_func)
    return eda


def create_feature_selection_node():
    """Node for feature selection"""
    feature_select = Block(name='Select Features')
    feature_select.add_input()
    feature_select.add_output()
    feature_select.add_option(name='drop_columns', type='input', value='')

    def feature_select_func(self):
        data = self.get_interface(name='Input')
        drop_cols = self.get_option(name='drop_columns')

        if data is not None:
            df = data.copy()
            if drop_cols:
                cols_to_drop = [col.strip() for col in drop_cols.split(',')]
                cols_to_drop = [col for col in cols_to_drop if col in df.columns]
                if cols_to_drop:
                    df = df.drop(columns=cols_to_drop)
                    st.info(f"Dropped columns: {', '.join(cols_to_drop)}")

            self.set_interface(name='Output', value=df)

    feature_select.add_compute(feature_select_func)
    return feature_select


def create_train_model_node():
    """Node for training ML models"""
    train = Block(name='Train Model')
    train.add_input()
    train.add_output()
    train.add_option(name='problem_type', type='select',
                     items=['Classification', 'Regression'])
    train.add_option(name='target_column', type='input', value='')
    train.add_option(name='train_size', type='slider', min=0.5, max=0.9, value=0.8, step=0.05)

    def train_func(self):
        data = self.get_interface(name='Input')
        problem_type = self.get_option(name='problem_type')
        target_col = self.get_option(name='target_column')
        train_size = self.get_option(name='train_size')

        if data is not None and target_col and target_col in data.columns:
            try:
                with st.spinner('Training models...'):
                    if problem_type == 'Classification':
                        from pycaret.classification import setup, compare_models, pull
                        setup(data=data, target=target_col,
                              train_size=train_size,
                              session_id=123,
                              verbose=False)
                        best = compare_models(verbose=False)
                        results = pull()
                    else:
                        from pycaret.regression import setup, compare_models, pull
                        setup(data=data, target=target_col,
                              train_size=train_size,
                              session_id=123,
                              verbose=False)
                        best = compare_models(verbose=False)
                        results = pull()

                    st.session_state.best_model = best
                    st.session_state.ml_results = results
                    st.success("✅ Model training completed!")

                self.set_interface(name='Output', value=best)
            except Exception as e:
                st.error(f"Error training model: {str(e)}")

    train.add_compute(train_func)
    return train


def create_evaluate_model_node():
    """Node for evaluating model"""
    evaluate = Block(name='Evaluate Model')
    evaluate.add_input()
    evaluate.add_output()

    def evaluate_func(self):
        model = self.get_interface(name='Input')

        if model is not None and st.session_state.get('ml_results') is not None:
            st.subheader("📊 Model Performance")
            st.dataframe(st.session_state.ml_results.head(5))
            self.set_interface(name='Output', value=model)

    evaluate.add_compute(evaluate_func)
    return evaluate


def create_output_node():
    """Node for final output"""
    output = Block(name='Output')
    output.add_input()

    def output_func(self):
        result = self.get_interface(name='Input')
        if result is not None:
            if isinstance(result, pd.DataFrame):
                st.session_state.processed_data = result
                st.success(f"✅ Pipeline complete! Data shape: {result.shape}")
            else:
                st.success("✅ Model ready for download!")

    output.add_compute(output_func)
    return output


def get_all_nodes():
    """Return all available nodes"""
    return [
        create_data_input_node(),
        create_remove_duplicates_node(),
        create_handle_missing_node(),
        create_encode_categorical_node(),
        create_feature_selection_node(),
        create_eda_node(),
        create_train_model_node(),
        create_evaluate_model_node(),
        create_output_node()
    ]
