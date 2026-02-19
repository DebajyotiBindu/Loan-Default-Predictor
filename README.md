## Loan Default Predictor

A machine learning project that uses an Artificial Neural Network (ANN) to predict the likelihood of a loan applicant defaulting on their payment.

### Project Overview
This project processes borrower data (FICO scores, debt-to-income ratios, etc.) to classify loans as "Safe" or "High Risk." It includes a full data processing pipeline, a trained TensorFlow model, and a FastAPI deployment script.

### Tech Stack
* Language: Python 3.x
* Frameworks: TensorFlow (Keras), FastAPI
* Libraries: Scikit-Learn, Pandas, NumPy, Joblib, Uvicorn
* Model Type: Artificial Neural Network

1. Installation
Clone the project and install the required packages:

<pre>
pip install -r requirements.txt
</pre>

2. Training the Model
To retrain the model or update weights:
<pre>
python src/model_training/modelling.py
</pre>

3. Launching the API
Start the FastAPI server using Uvicorn:
<pre>
python main.py
The server will start at http://127.0.0.1:8000.
</pre>
4. Testing
Access the interactive API documentation at:
<pre>
http://127.0.0.1:8000/docs
</pre>

### Model Performance
To handle the imbalance in the dataset (fewer defaults than successful payments), the model uses:
Class Weights: Set at 1:2.5 to prioritize identifying defaults.
Custom Threshold: Set at 0.5 to increase sensitivity (Recall) for high-risk cases.
