
import streamlit as st

from langchain_core.messages import HumanMessage, AIMessage

from agent import get_agent_response


# --------------------------------------------------
# 1. Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="AI ReAct Assistant",
    page_icon="🤖",
    layout="centered",
)


# --------------------------------------------------
# 2. Application Header
# --------------------------------------------------

st.title("🤖 AI ReAct Assistant")

st.caption(
    "Powered by Groq, LangChain, Tavily Search and Weather API"
)


# --------------------------------------------------
# 3. Initialize Chat History
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# 4. Clear Chat Button
# --------------------------------------------------

if st.sidebar.button("🗑️ Clear Conversation"):

    st.session_state.messages = []

    st.rerun()


# --------------------------------------------------
# 5. Display Previous Messages
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# --------------------------------------------------
# 6. Accept User Input
# --------------------------------------------------

user_input = st.chat_input(
    "Ask me anything..."
)


if user_input:

    # Display user message
    with st.chat_message("user"):

        st.markdown(user_input)

    # Save user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input,
    })

    # Convert previous messages into LangChain format
    chat_history = []

    for message in st.session_state.messages[:-1]:

        if message["role"] == "user":

            chat_history.append(
                HumanMessage(content=message["content"])
            )

        else:

            chat_history.append(
                AIMessage(content=message["content"])
            )

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner("AI agent is thinking..."):

            try:

                response = get_agent_response(
                    user_input=user_input,
                    chat_history=chat_history,
                )

                st.markdown(response)

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response,
                })

            except Exception as exc:

                error_message = (
                    f"Something went wrong: {str(exc)}"
                )

                st.error(error_message)
