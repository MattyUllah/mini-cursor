import streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_community.llms import Ollama
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END
from typing import TypedDict

# Set page config
st.set_page_config(page_title="Website Generator with Llama3", layout="centered")
st.title("🌐 Website Generator using LangChain, LangGraph & Llama3")

# Ask the user for input through Streamlit UI
website_type = st.text_input("What kind of website do you want? (e.g., E-commerce, Portfolio, Blog)")
features = st.text_area("What features should it include? (e.g., Login, Shopping Cart, Contact Form)")
pages = st.number_input("How many pages should it have?", min_value=1, step=1)

submit = st.button("Generate Website Code")

# Define LLM instance
llm = Ollama(model="llama3")

# Define prompt templates
summarize_prompt = PromptTemplate.from_template("""
Summarize the user's request clearly and briefly:
Website Type: {website_type}
Features: {features}
Pages: {pages}
""")

code_prompt = PromptTemplate.from_template("""
Generate a complete frontend project structure (HTML, CSS, JS files) with code based on the following request:
Website Type: {website_type}
Features: {features}
Pages: {pages}

Ensure each file has relevant, functional content.
""")

explanation_prompt = PromptTemplate.from_template("""
Explain the folder structure and contents of the website code in a beginner-friendly way.
Code:
{code}
""")

# Output parser
parser = StrOutputParser()

# Define state
class GraphState(TypedDict):
    website_type: str
    features: str
    pages: int
    summary: str
    code: str
    explanation: str

# LangGraph node functions
def summarizer(state: GraphState) -> GraphState:
    prompt = summarize_prompt.invoke(state)
    summary = parser.invoke(llm.invoke(prompt))
    return {**state, "summary": summary}

def generator(state: GraphState) -> GraphState:
    prompt = code_prompt.invoke(state)
    code = parser.invoke(llm.invoke(prompt))
    return {**state, "code": code}

def explainer(state: GraphState) -> GraphState:
    prompt = explanation_prompt.invoke({"code": state["code"]})
    explanation = parser.invoke(llm.invoke(prompt))
    return {**state, "explanation": explanation}

# Define LangGraph workflow
builder = StateGraph(GraphState)

builder.add_node("summarizer", summarizer)
builder.add_node("generator", generator)
builder.add_node("explainer", explainer)

builder.set_entry_point("summarizer")
builder.add_edge("summarizer", "generator")
builder.add_edge("generator", "explainer")
builder.add_edge("explainer", END)

graph = builder.compile()

# Execute workflow
if submit and website_type and features and pages:
    with st.spinner("Generating your website code using Llama3..."):
        final_state = graph.invoke({
            "website_type": website_type,
            "features": features,
            "pages": pages,
            "summary": "",
            "code": "",
            "explanation": ""
        })

    st.subheader("✅ Summary of Request")
    st.markdown(final_state["summary"])

    st.subheader("📁 Website Code")
    st.code(final_state["code"], language='html')

    st.subheader("📘 Code Explanation")
    st.markdown(final_state["explanation"])

    st.success("Website code generated successfully!")
else:
    st.info("Please fill in all fields and click 'Generate Website Code'.")
