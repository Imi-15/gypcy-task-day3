import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
import os

# --- Streamlit Page Configuration ---
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Prediction App")
st.write("Train a model on housing data and predict house prices based on features.")

# --- 1. Data Loading ---
st.header("📊 Step 1: Data Loading")

# Create sample data if file doesn't exist
@st.cache_data
def load_data():
    csv_path = 'Housing.csv'
    
    # If Housing.csv exists in current directory, load it
    if os.path.exists(csv_path):
        house = pd.read_csv(csv_path)
    else:
        # Create sample housing data if file not found
        st.warning("Housing.csv not found. Using sample data. Please provide your own Housing.csv file.")
        house = pd.DataFrame({
            'area': [7420, 4600, 5850, 8200, 6500],
            'bedrooms': [4, 4, 3, 4, 3],
            'bathrooms': [2, 2, 2, 3, 2],
            'stories': [2, 1, 1, 2, 1],
            'mainroad': ['yes', 'yes', 'no', 'yes', 'no'],
            'guestroom': ['no', 'no', 'yes', 'no', 'yes'],
            'basement': ['yes', 'no', 'no', 'yes', 'no'],
            'hotwaterheating': ['no', 'no', 'no', 'yes', 'no'],
            'airconditioning': ['yes', 'no', 'yes', 'yes', 'no'],
            'parking': [2, 1, 1, 3, 2],
            'prefarea': ['yes', 'no', 'no', 'yes', 'no'],
            'furnishingstatus': ['unfurnished', 'furnished', 'semi-furnished', 'unfurnished', 'furnished'],
            'price': [13300000, 6750000, 4500000, 16100000, 5500000]
        })
    
    return house

house = load_data()

st.write("**Data Summary:**")
st.dataframe(house.head(), use_container_width=True)

st.write(f"\n**Missing Values:**")
missing_values = house.isna().sum()
if missing_values.sum() == 0:
    st.success("✓ No missing values found!")
else:
    st.dataframe(missing_values)

st.write(f"\n**Dataset Shape:** {house.shape[0]} rows, {house.shape[1]} columns")

# --- 2. Feature and Target Separation ---
st.header("🔧 Step 2: Feature Engineering")

X = house.drop(['price', 'mainroad', 'prefarea'], axis=1)
Y = house['price']

st.write("**Features (X) dropped columns:** price, mainroad, prefarea")
st.write(f"**Features shape:** {X.shape}")
st.write(f"**Target shape:** {Y.shape}")

# --- 3. Categorical Feature Encoding (Preprocessing) ---
st.header("⚙️ Step 3: Data Preprocessing")

st.write("**Processing categorical features...**")

# One-hot encode 'furnishingstatus'
X = pd.get_dummies(X, columns=['furnishingstatus'], drop_first=True)
st.write("✓ One-hot encoded 'furnishingstatus'")

# Map binary 'yes'/'no' columns to 1/0
binary_columns = ['guestroom', 'basement', 'hotwaterheating', 'airconditioning']
for col in binary_columns:
    X[col] = X[col].map({'yes': 1, 'no': 0})
st.write("✓ Converted binary columns (yes/no → 1/0)")

st.write("\n**Processed Features (first few rows):**")
st.dataframe(X.head(), use_container_width=True)
st.write(f"**Final feature columns:** {list(X.columns)}")

# --- 4. Model Training ---
st.header("🤖 Step 4: Model Training")

model = LinearRegression()
model.fit(X, Y)

# Display model coefficients
coefficients_df = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
}).sort_values('Coefficient', ascending=False)

st.write("**Linear Regression Model Trained Successfully!**")
st.write(f"\n**Model Coefficients:**")
st.dataframe(coefficients_df, use_container_width=True)
st.write(f"**Intercept:** {model.intercept_:,.2f}")

# --- 5. Interactive Prediction Tool ---
st.header("🔮 Step 5: House Price Prediction")

st.write("Enter house details below to predict the price:")

# Create a form for user input
with st.form(key='prediction_form'):
    col1, col2 = st.columns(2)
    
    with col1:
        area = st.number_input("Area (in sq ft)", min_value=100, max_value=15000, value=5000, step=100)
        bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, value=3, step=1)
        bathrooms = st.number_input("Number of Bathrooms", min_value=1, max_value=8, value=2, step=1)
        stories = st.number_input("Number of Stories", min_value=1, max_value=4, value=1, step=1)
        parking = st.number_input("Number of Parking Spaces", min_value=0, max_value=10, value=2, step=1)
    
    with col2:
        guestroom = st.selectbox("Guest Room?", options=['no', 'yes'])
        basement = st.selectbox("Basement?", options=['no', 'yes'])
        hotwaterheating = st.selectbox("Hot Water Heating?", options=['no', 'yes'])
        airconditioning = st.selectbox("Air Conditioning?", options=['no', 'yes'])
        furnishingstatus = st.selectbox("Furnishing Status", options=['furnished', 'semi-furnished', 'unfurnished'])
    
    submit_button = st.form_submit_button("🔍 Predict House Price")

# Process prediction when form is submitted
if submit_button:
    # Create new house data dictionary
    new_house_data = {
        'area': area,
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'stories': stories,
        'guestroom': guestroom,
        'basement': basement,
        'hotwaterheating': hotwaterheating,
        'airconditioning': airconditioning,
        'parking': parking,
        'furnishingstatus': furnishingstatus
    }
    
    # Convert to DataFrame
    new_input_df = pd.DataFrame([new_house_data])
    
    # Apply preprocessing (same as training data)
    # 1. Binary columns mapping
    binary_cols_to_map = ['guestroom', 'basement', 'hotwaterheating', 'airconditioning']
    for col in binary_cols_to_map:
        new_input_df[col] = new_input_df[col].map({'yes': 1, 'no': 0})
    
    # 2. One-hot encode 'furnishingstatus'
    temp_dummies = pd.get_dummies(new_input_df['furnishingstatus'], prefix='furnishingstatus')
    
    # Ensure all expected dummy columns are present
    for col_name in ['furnishingstatus_semi-furnished', 'furnishingstatus_unfurnished']:
        if col_name not in temp_dummies.columns:
            temp_dummies[col_name] = 0
    
    # Drop original 'furnishingstatus' and concatenate dummy variables
    new_input_df = pd.concat([
        new_input_df.drop(columns=['furnishingstatus']),
        temp_dummies[['furnishingstatus_semi-furnished', 'furnishingstatus_unfurnished']]
    ], axis=1)
    
    # Ensure column order matches training data
    trained_X_columns = X.columns.tolist()
    final_new_input = new_input_df[trained_X_columns]
    
    # Make prediction
    predicted_price = model.predict(final_new_input)[0]
    
    # Display results
    st.success("✅ Prediction Complete!")
    
    result_col1, result_col2 = st.columns(2)
    with result_col1:
        st.metric("Predicted House Price", f"${predicted_price:,.2f}")
    
    with result_col2:
        st.write("\n**Input Summary:**")
        input_summary = pd.DataFrame([new_house_data])
        st.dataframe(input_summary, use_container_width=True)

# --- Footer ---
st.markdown("---")
st.markdown("""
### 📝 Instructions:
1. Ensure you have a `Housing.csv` file in the same directory as this script
2. The CSV should contain columns: area, bedrooms, bathrooms, stories, mainroad, guestroom, basement, hotwaterheating, airconditioning, parking, prefarea, furnishingstatus, price
3. Fill in the house details in the form above
4. Click "Predict House Price" to get the model's prediction

### 🛠️ Setup Instructions:
```bash
pip install -r requirements.txt
streamlit run Day3.py
```
""")
