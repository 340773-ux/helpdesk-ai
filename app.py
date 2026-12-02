
import streamlit as st
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# Page setup
st.set_page_config(page_title="HelpDesk AI", page_icon="💻")

st.title("HelpDesk AI")
st.write("Enter a support request and AI will sort it into the correct category.")

# Warning message
st.info(
    "Classroom prototype trained on fictional examples. Predictions may be "
    "incorrect. Unrelated requests may still receive a category."
)

# Find the CSV file
DATA_FILE = Path(__file__).parent / "tickets.csv"


# Train and evaluate the AI
@st.cache_resource
def train_model(csv_contents):

    from io import StringIO

    data = pd.read_csv(StringIO(csv_contents))

    # Check columns
    if not {"request", "category"}.issubset(data.columns):
        raise ValueError("The CSV must contain request and category columns.")

    # Check for missing or blank values
    if data[["request", "category"]].isna().any().any():
        raise ValueError("Some requests or categories are empty.")

    if data["request"].astype(str).str.strip().eq("").any():
        raise ValueError("Some requests are blank.")

    if data["category"].astype(str).str.strip().eq("").any():
        raise ValueError("Some categories are blank.")

    # Check dataset size and categories
    expected = {
        "Technology": 30,
        "Billing": 30,
        "Account Access": 30
    }

    if len(data) != 90 or data["category"].value_counts().to_dict() != expected:
        raise ValueError(
            "The dataset must have exactly 90 requests: "
            "30 Technology, 30 Billing, and 30 Account Access."
        )

    # Split training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        data["request"],
        data["category"],
        test_size=0.20,
        random_state=42,
        stratify=data["category"]
    )

    # Create the AI model
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    # Train using training data only
    model.fit(X_train, y_train)

    # Test the model
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test), data["category"].value_counts()


# Load the dataset
if not DATA_FILE.exists():

    st.error("Could not find tickets.csv. Put it in the same folder as app.py.")

else:

    try:
        csv_contents = DATA_FILE.read_text(encoding="utf-8-sig")

        model, accuracy, test_size, counts = train_model(csv_contents)

        # Dataset information
        st.subheader("Dataset Information")

        st.write("Total requests:", int(counts.sum()))

        st.write("Technology:", int(counts.get("Technology", 0)))
        st.write("Billing:", int(counts.get("Billing", 0)))
        st.write("Account Access:", int(counts.get("Account Access", 0)))

        # Model results
        st.subheader("AI Model Performance")

        st.metric("Test Accuracy", f"{accuracy:.1%}")
        st.write("Number of test examples:", test_size)

        st.caption(
            "Accuracy measures performance on fictional test data. "
            "It does not measure confidence in an individual prediction."
        )

        # Request input
        st.divider()

        st.subheader("Classify a Support Request")

        request = st.text_area(
            "Enter your support request:",
            height=150,
            placeholder="Example: My computer keeps freezing."
        )

        if st.button("Classify Request", type="primary"):

            if not request.strip():
                st.warning("Please enter a support request first.")

            else:
                prediction = model.predict([request])[0]

                st.subheader("Predicted Category")
                st.success(prediction)

        # Example requests
        st.divider()

        st.subheader("Example Requests")

        st.write("1. My laptop keeps freezing.")
        st.write("2. I was charged twice for my subscription.")
        st.write("3. I forgot my account password.")

        # How it works
        st.divider()

        st.subheader("How It Works")

        st.write("1. Enter a support request.")
        st.write("2. AI reads the words in the request.")
        st.write("3. AI predicts a category.")
        st.write("4. The category is displayed on the screen.")

    except (ValueError, pd.errors.ParserError, UnicodeError) as error:
        st.error("There is a problem with tickets.csv.")
        st.write(str(error))
