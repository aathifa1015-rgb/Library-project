import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()

# Project file locations
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "data" / "library_catalogue.csv"
PROMPT_PATH = BASE_DIR / "prompts" / "search_prompt.txt"

# Streamlit page configuration
st.set_page_config(
    page_title="AI Library Catalogue Assistant",
    page_icon="📚",
    layout="wide"
)

# Application heading
st.title("📚 AI Library Catalogue Search Assistant")
st.write(
    "Find suitable books from your library using "
    "AI-powered search and recommendations."
)

# Load catalogue
@st.cache_data
def load_catalogue():
    df = pd.read_csv(CSV_PATH)
    df.columns = df.columns.str.strip()

    required_columns = [
        "book_id",
        "title",
        "author",
        "subject",
        "level",
        "copies_available",
        "shelf"
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing CSV columns: {missing}")

    df["copies_available"] = pd.to_numeric(
        df["copies_available"], errors="coerce"
    ).fillna(0)

    return df

# Check required files
if not CSV_PATH.exists():
    st.error("Library catalogue CSV file was not found.")
    st.stop()

if not PROMPT_PATH.exists():
    st.error("AI search prompt file was not found.")
    st.stop()

# Load data
try:
    catalogue = load_catalogue()
except Exception as error:
    st.error(f"Unable to load catalogue: {error}")
    st.stop()

# Read AI instructions
system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

# Display catalogue statistics
total_books = len(catalogue)
available_books = int(
    (catalogue["copies_available"] > 0).sum()
)

col1, col2, col3 = st.columns(3)

col1.metric("Total Book Records", total_books)
col2.metric("Available Titles", available_books)
col3.metric(
    "Unavailable Titles",
    total_books - available_books
)

st.divider()

# Sidebar
with st.sidebar:
    st.header("📖 Library Information")
    st.write(f"Total records: {total_books}")
    st.write(f"Available titles: {available_books}")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    with st.expander("View Complete Catalogue"):
        st.dataframe(
            catalogue,
            use_container_width=True,
            hide_index=True
        )

# Check Groq API key
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error(
        "Groq API key is missing. Please configure it in your .env file."
    )
    st.stop()

# Initialize Groq client
client = Groq(api_key=api_key)

# Add catalogue information to AI instructions
catalogue_data = catalogue.to_csv(index=False)

full_system_prompt = f"""
{system_prompt}

IMPORTANT CATALOGUE RULES:

Use ONLY the following library catalogue records.
Do not invent or modify any book details.

The catalogue contains these exact fields:
book_id, title, author, subject, level,
copies_available, shelf.

Availability rules:
- copies_available greater than zero means Available.
- copies_available equal to zero means Not Available.
- Report the exact number of available copies.
- Use the exact shelf value provided in the catalogue.

If no suitable books match, explain that clearly.

LIBRARY CATALOGUE DATA:

{catalogue_data}
"""

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! 👋 Welcome to the AI Library Assistant. "
                "What type of book are you looking for?"
            )
        }
    ]

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
user_query = st.chat_input(
    "Ask me to find books, subjects, authors or difficulty levels..."
)

if user_query:
    # Display user message
    st.session_state.messages.append(
        {"role": "user", "content": user_query}
    )

    with st.chat_message("user"):
        st.markdown(user_query)

    # Generate AI response
    with st.chat_message("assistant"):
        with st.spinner("Searching the catalogue and generating recommendations..."):

            try:
                response = client.chat.completions.create(
                    model="openai/gpt-oss-120b",
                    messages=[
                        {
                            "role": "system",
                            "content": full_system_prompt
                        },
                        {
                            "role": "user",
                            "content": user_query
                        }
                    ],
                    temperature=0.2,
                    max_tokens=1200
                )

                answer = response.choices[0].message.content

                if not answer:
                    answer = "The AI returned an empty response. Please try again."

            except Exception as error:
                answer = (
                    "Sorry, an error occurred while contacting Groq. "
                    "Please check your internet connection, API key, "
                    "model availability and API limits.\n\n"
                    f"Technical details: {error}"
                )

            st.markdown(answer)

    # Save assistant response
    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )

