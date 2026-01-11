# 🤖 No-Code ML Pipeline

A comprehensive no-code machine learning pipeline built with Streamlit, YData-Profiling, PyCaret, and Barfi. Perfect for non-programmers and data analysts who want to perform ML analysis without writing code!

## ✨ Features

### 🎯 Guided Mode (Beginner-Friendly)
Step-by-step wizard that guides you through:
1. **Data Upload** - Support for CSV and Excel files
2. **Data Processing** - Clean, transform, and prepare your data
3. **EDA Analysis** - Comprehensive exploratory data analysis with YData-Profiling
4. **ML Training** - Automated model training and comparison with PyCaret
5. **Results & Download** - Evaluate and download your trained model

### 🔧 Visual Workflow Mode (Advanced)
Drag-and-drop interface powered by Barfi:
- Build custom ML pipelines visually
- Connect processing blocks in any order
- Real-time workflow execution
- Perfect for experimenting with different approaches

## 🚀 Quick Start

### Installation

1. Clone this repository:
```bash
git clone https://github.com/palscruz23/vibe-ML.git
cd vibe-ML
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Running the Application

#### Option 1: Guided Mode (Recommended for beginners)
```bash
streamlit run app_with_barfi.py
```
Then select "🎯 Guided Mode" in the interface.

#### Option 2: Simple Interface (No Barfi)
```bash
streamlit run app.py
```

## 📚 Usage Guide

### For Beginners (Guided Mode)

1. **Upload Your Data**
   - Supported formats: CSV, Excel (.xlsx, .xls)
   - Ensure first row contains column names
   - Data should be structured in rows and columns

2. **Process Your Data**
   - Remove duplicates
   - Handle missing values (drop, fill with mean/median/mode)
   - Remove unnecessary columns
   - Encode categorical variables (text to numbers)

3. **Analyze Your Data**
   - Generate comprehensive EDA report
   - View distributions, correlations, and statistics
   - Download HTML report for sharing

4. **Train ML Models**
   - Choose problem type:
     - **Classification**: Predict categories (e.g., Yes/No, Spam/Ham)
     - **Regression**: Predict numbers (e.g., price, temperature)
   - Select target column (what you want to predict)
   - Automatically compares multiple algorithms
   - Select the best performing model

5. **Download Results**
   - Get your trained model (.pkl file)
   - Download comparison results (CSV)
   - Use the model in your Python applications

### For Advanced Users (Visual Workflow Mode)

1. **Upload Data** using the sidebar
2. **Build Your Pipeline**:
   - Drag blocks from the palette
   - Connect blocks: Output → Input
   - Configure block options
3. **Execute Workflow** by clicking "Run"
4. **View Results** and download your model

## 🧩 Available Workflow Blocks

- **Data Input**: Load your dataset
- **Remove Duplicates**: Clean duplicate rows
- **Handle Missing Values**: Drop or fill missing data
- **Encode Categorical**: Convert text to numbers
- **Select Features**: Choose relevant columns
- **EDA Report**: Generate profiling report
- **Train Model**: Compare ML algorithms
- **Evaluate Model**: View performance metrics
- **Output**: Final results

## 🎓 Example Use Cases

### Classification Examples
- Customer churn prediction
- Spam email detection
- Disease diagnosis
- Sentiment analysis
- Credit default prediction

### Regression Examples
- House price prediction
- Sales forecasting
- Temperature prediction
- Stock price prediction
- Demand forecasting

## 📊 Understanding ML Metrics

### Classification Metrics
- **Accuracy**: Percentage of correct predictions (higher is better)
- **Precision**: Reliability of positive predictions
- **Recall**: How many positives were found
- **F1 Score**: Balance between precision and recall

### Regression Metrics
- **R² Score**: How well model explains variance (0-1, higher is better)
- **MAE**: Mean Absolute Error (lower is better)
- **RMSE**: Root Mean Squared Error (lower is better, penalizes large errors)

## 🛠️ Technical Stack

- **Streamlit**: Web interface and user interaction
- **YData-Profiling**: Comprehensive EDA reports
- **PyCaret**: Automated ML training and comparison
- **Barfi**: Visual workflow builder
- **Pandas**: Data manipulation
- **Scikit-learn**: ML preprocessing

## 💡 Tips for Best Results

1. **Data Quality**
   - Ensure clean, well-formatted data
   - Remove or handle missing values
   - Remove irrelevant columns

2. **Feature Engineering**
   - Encode categorical variables
   - Scale numerical features if needed
   - Create meaningful features from existing data

3. **Model Selection**
   - Start with all models, then narrow down
   - Use cross-validation (5 folds is a good default)
   - Consider training time vs. performance trade-off

4. **Evaluation**
   - Check multiple metrics, not just one
   - Ensure no data leakage
   - Test on separate validation data

## 🔧 Troubleshooting

### Common Issues

**Issue**: "Error loading file"
- **Solution**: Check file format (CSV or Excel), ensure proper encoding

**Issue**: "Error training model"
- **Solution**: Ensure target column is selected, handle missing values, encode categorical variables

**Issue**: "Model performance is poor"
- **Solution**: Try different preprocessing, add more data, remove outliers, feature engineering

**Issue**: Barfi workflow not executing
- **Solution**: Ensure all nodes are properly connected, upload data first

## 📦 Project Structure

```
vibe-ML/
├── app.py                  # Simple guided mode (no Barfi)
├── app_with_barfi.py      # Full app with guided + visual modes
├── barfi_nodes.py         # Custom Barfi workflow nodes
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## 🚀 Advanced Usage

### Using Your Trained Model

After downloading your model (.pkl file):

```python
import pickle
import pandas as pd

# Load model
with open('best_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Load new data
new_data = pd.read_csv('new_data.csv')

# Make predictions
predictions = model.predict(new_data)

# Get prediction probabilities (classification only)
probabilities = model.predict_proba(new_data)

print(predictions)
```

### Customizing the Pipeline

You can create custom Barfi nodes in `barfi_nodes.py`:

```python
def create_custom_node():
    node = Block(name='Custom Processing')
    node.add_input()
    node.add_output()

    def custom_func(self):
        data = self.get_interface(name='Input')
        # Your custom processing
        processed = data  # your logic here
        self.set_interface(name='Output', value=processed)

    node.add_compute(custom_func)
    return node
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- **Streamlit** - Amazing framework for ML apps
- **YData-Profiling** - Comprehensive data profiling
- **PyCaret** - Low-code ML library
- **Barfi** - Visual workflow builder

## 📞 Support

For questions or issues:
1. Check the troubleshooting section
2. Review the usage guide
3. Open an issue on GitHub

---

**Happy Machine Learning!** 🚀🤖

Built with ❤️ for making ML accessible to everyone.
