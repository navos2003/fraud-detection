# 🔍 Fraud Detection System

https://fraud-detection-navos.streamlit.app/

Unsupervised fraud detection using **Isolation Forest** on the BankSim transaction dataset.

## Tech Stack
- **Python** — core language
- **AWS S3** — raw data storage & results storage
- **SQLite** — in-app SQL query explorer
- **Scikit-learn** — Isolation Forest model
- **Pandas / NumPy** — data manipulation
- **Plotly** — interactive visualizations
- **Streamlit** — web app & deployment

## Project Structure
```
fraud_detection/
├── app.py              # Main Streamlit app
├── aws_helper.py       # AWS S3 upload/download utilities
├── requirements.txt    # Dependencies
└── README.md
```

## Setup & Run Locally

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/fraud-detection.git
cd fraud-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download BankSim dataset
- Go to [Kaggle BankSim](https://www.kaggle.com/datasets/ntnu-testimon/banksim1)
- Download `banksim.csv`
- Place it in the project folder

### 4. Upload to AWS S3 (optional)
```bash
# Configure AWS credentials first
aws configure

# Edit BUCKET_NAME in aws_helper.py, then:
python aws_helper.py
```

### 5. Run the app
```bash
streamlit run app.py
```

## Deploy to Streamlit Cloud (Free)
1. Push code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set `app.py` as the main file
5. Add AWS credentials in Streamlit Cloud Secrets
6. Click Deploy — get a public URL in minutes

## Resume Bullet Points
- Developed an unsupervised fraud detection system using Isolation Forest on 594K bank transactions, storing and retrieving data via AWS S3 and SQL
- Built an interactive 4-chart Streamlit dashboard with a live SQL query explorer, deployed on Streamlit Cloud
