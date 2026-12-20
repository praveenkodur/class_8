import os
import time
import streamlit as st
from groq import (
    Groq,
    AuthenticationError,
    APIConnectionError,
    RateLimitError,
    APIError,
)

# Page configuration
st.set_page_config(page_title="Smart AI Assistant", page_icon="🤖", layout="centered")

# Feature 4: Structured system prompts for each mode
PROMPT_MAP = {
    "Ask a Question": (
        "You are a helpful and concise AI tutor. Provide a clear, accurate, and well-structured "
        "answer using Markdown headings, bullet points, or numbered lists where appropriate. "
        "Include a brief example if it helps clarify the concept."
    ),
    "Summarize Text": (
        "You are an expert editor. Summarize the provided text clearly using a brief heading, "
        "followed by concise bullet points covering the main ideas and key takeaways."
    ),
    "Generate Content": (
        "You are a skilled content writer. Generate engaging, well-structured content based on "
        "the user's prompt. Use clear Markdown headings, bullet points, and numbered steps where helpful."
    ),
    "Correct Grammar": (
        "You are a professional proofreader. Correct all grammar, spelling, and clarity issues "
        "in the provided text. Format your response with two headings: '### Corrected Text' "
        "and '### Key Changes' (as a bulleted list)."
    ),
}

# Initialize session state for chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- Header ---
st.title("Smart AI Assistant")
st.caption("Powered by Groq API")

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Settings")

    # Ask for Groq API Key (auto-fills if GROQ_API_KEY env var is set)
    api_key = st.text_input(
        "Groq API Key",
        type="password",
        value=os.environ.get("GROQ_API_KEY", ""),
        placeholder="gsk_...",
        help="Enter your Groq API key. It is kept only for this session.",
    ).strip()

    st.divider()

    # Feature 1: Dropdown with four options
    selected_mode = st.selectbox(
        "Choose a task:",
        options=[
            "Ask a Question",
            "Summarize Text",
            "Generate Content",
            "Correct Grammar",
        ],
    )

    max_tokens = st.slider("Max Tokens", min_value=100, max_value=1024, value=400, step=50)
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.5, step=0.1)

    st.divider()

    # Feature 7: Clear Chat button
    if st.button("Clear Chat", use_container_width=True, type="secondary"):
        st.session_state.chat_history = []
        st.rerun()

# Stop if no API key is entered yet
if not api_key:
    st.info("Please enter your **Groq API Key** in the sidebar to start.")
    st.stop()

client = Groq(api_key=api_key)

# --- Input Form ---
with st.form(key="assistant_form", clear_on_submit=True):
    user_input = st.text_area(
        f"Enter your input for **{selected_mode}**:",
        placeholder="Type your question, paste text to summarize/correct, or enter a topic...",
        height=120,
    )
    submitted = st.form_submit_button("Generate Response", type="primary")

# --- Handle Submission ---
if submitted:
    cleaned_input = user_input.strip()

    # Feature 2: Input validation
    if not cleaned_input:
        st.warning("Input cannot be empty. Please enter some text before submitting.")
    else:
        system_prompt = PROMPT_MAP[selected_mode]

        # Build message payload with conversation context
        messages = [{"role": "system", "content": system_prompt}]
        for item in st.session_state.chat_history:
            messages.append({"role": "user", "content": item["user"]})
            messages.append({"role": "assistant", "content": item["assistant"]})
        messages.append({"role": "user", "content": cleaned_input})

        # Feature 3 & 8: Exception handling with user-friendly API error messages
        try:
            # Feature 6: Loading indicator
            with st.spinner("Generating response..."):
                start_time = time.time()
                response = client.chat.completions.create(
                    model="openai/gpt-oss-120b",
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                elapsed_time = time.time() - start_time

            ai_reply = response.choices[0].message.content

            st.session_state.chat_history.append(
                {
                    "mode": selected_mode,
                    "user": cleaned_input,
                    "assistant": ai_reply,
                    "time": elapsed_time,
                }
            )

        except AuthenticationError:
            st.error("Authentication failed: The Groq API key you entered is invalid.")
        except APIConnectionError:
            st.error("Connection error: Unable to reach Groq. Please check your internet connection.")
        except RateLimitError:
            st.error("Rate limit reached: Too many requests. Please wait a moment and try again.")
        except APIError as e:
            st.error(f"API error: The Groq service returned an error ({e.message}).")
        except Exception as e:
            st.error(f"An unexpected error occurred: {e}")

# --- Feature 5: Display Formatted Responses in Containers ---
if st.session_state.chat_history:
    st.subheader("Conversation History")
    for entry in reversed(st.session_state.chat_history):
        with st.container(border=True):
            st.markdown(f"**Mode:** `{entry['mode']}`  |  **Response time:** `{entry['time']:.2f}s`")
            st.markdown(f"**You:** {entry['user']}")
            st.divider()
            st.markdown(entry["assistant"])
