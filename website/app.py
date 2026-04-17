from flask import Flask, render_template, request, session
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt
import seaborn as sns

app = Flask(__name__)

# Set up the session
app.config['SECRET_KEY'] = 'mysecret'

# Load the dataset
data = pd.read_excel('E comm.xlsx')  # Make sure your dataset file name is correct

# List of categorical columns
categorical_columns = ['PreferredLoginDevice', 'PreferredPaymentMode', 'Gender', 'PreferedOrderCat', 'MaritalStatus']

# Function for encoding categorical data
def encode_data(data):
    le = LabelEncoder()
    for col in categorical_columns:
        if col in data.columns:
            data[col] = le.fit_transform(data[col])  # Label encoding
    return data

# Initialize the model variable (global variable for storing the trained model)
trained_model = None

# Route for the main page
@app.route('/')
def index():
    return render_template('index.html')

# Route to show model introduction and data input
@app.route('/about')
def about():
    return render_template('about.html')

# Route to handle model selection and display results
import joblib  # Import joblib for model saving

@app.route('/run_model', methods=['POST'])
def run_model():
    global trained_model  # Use the global model variable
    
    model_name = request.form['model_name']
    
    # Encode categorical columns
    data_encoded = encode_data(data)

    # Split the data into training and testing sets
    X = data_encoded.drop('Churn', axis=1)  # Features (excluding target column)
    y = data_encoded['Churn']  # Target column (Churn)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Initialize the model based on user input
    if model_name == 'XGBoost':
        trained_model = XGBClassifier()
    elif model_name == 'DecisionTree':
        trained_model = DecisionTreeClassifier()  # Initialize DecisionTreeClassifier
    
    # Train the model
    trained_model.fit(X_train, y_train)

    # Save the trained model to a file
    joblib.dump(trained_model, 'model.pkl')
    
    # Make predictions
    y_pred = trained_model.predict(X_test)

    # Calculate accuracy (or any other metrics)
    accuracy = trained_model.score(X_test, y_test)

    # Generate accuracy plot (or confusion matrix or any other graph)
    fig, ax = plt.subplots(figsize=(6, 6))
    sns.barplot(x=["Model Accuracy"], y=[accuracy], ax=ax)
    ax.set_title(f'{model_name} Model Accuracy')
    plt.tight_layout()
    
    # Save the figure to the 'static' folder
    fig.savefig('static/accuracy_plot.png')

    return render_template('index.html', accuracy=accuracy)


# Route to handle data prediction for a single user input
import joblib  # Import joblib for model loading

@app.route('/predict', methods=['POST'])
def predict():
    # Check if the model is available in the session
    if 'trained_model' not in session:
        return "Error: The model is not trained yet. Please select and train a model first."
    
    # Retrieve the trained model from session
    model = session['trained_model']
    
    # Get the user inputs from the form
    tenure = int(request.form['Tenure'])
    gender = int(request.form['Gender'])
    preferred_login_device = int(request.form['PreferredLoginDevice'])
    marital_status = int(request.form['MaritalStatus'])

    # Prepare the input data as a DataFrame for prediction
    input_data = pd.DataFrame({
        'Tenure': [tenure],
        'Gender': [gender],
        'PreferredLoginDevice': [preferred_login_device],
        'MaritalStatus': [marital_status]
    })

    # Ensure all required categorical columns are in the input data
    for col in categorical_columns:
        if col not in input_data.columns:
            input_data[col] = 0  # You can set a default value if the column is missing

    # Add missing columns from the training data (i.e., columns not included in the input)
    missing_columns = [col for col in data.columns if col not in input_data.columns]
    for col in missing_columns:
        input_data[col] = 0  # Add missing columns with default value (0)

    # Ensure the columns are in the same order as in the training data
    input_data = input_data[X_train.columns]  # Ensure the order is the same as during training

    # Encode categorical columns for input data
    input_data_encoded = encode_data(input_data)

    # Make prediction using the trained model
    prediction = model.predict(input_data_encoded)
    prediction_result = "Churn" if prediction[0] == 1 else "Non-Churn"

    return render_template('index.html', prediction=prediction_result, accuracy=None)

if __name__ == '__main__':
    app.run(debug=True)
