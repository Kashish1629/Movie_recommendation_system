# Movie Recommendation System

A **Movie Recommendation System** built using **Python**, **Flask**, and **Machine Learning**.  
It provides **content-based**, **collaborative filtering**, and **hybrid recommendations** for movies.

## Features

- Content-Based Recommendation
- Collaborative Filtering
- Hybrid Recommendation (combines both)
- Autocomplete movie search
- Simple web interface with Flask

## Installation

1. Clone the repository:

```
git clone <repository-url>
cd Movie_recommendation_system
```

2. Create and activate a virtual environment:

```
python -m venv .venv
# Windows
.venv\Scripts\activate
# Mac/Linux
source .venv/bin/activate
```

3. Install dependencies:

```
pip install -r requirements.txt
```

4. Run the Flask app:

```
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

## Project Structure

```
Movie_recommendation_system/
│
├── app.py                # Flask application
├── requirements.txt      # Python dependencies
├── README.md             # Project documentation
├── data/                 # Dataset files
│   ├── processed/
│   └── raw/
├── models/               # Saved ML models
└── templates/
    └── index.html        # Web interface
```

## Technologies

- Python, Pandas, Scikit-learn
- Flask
- Joblib
- HTML, CSS, JS

## License

MIT License
