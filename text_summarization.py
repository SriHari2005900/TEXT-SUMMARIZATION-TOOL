# STEP 1️⃣ : Install dependencies
!pip install transformers sentencepiece gradio datasets --quiet

# STEP 2️⃣ : Import necessary libraries
import gradio as gr
from transformers import pipeline
import textwrap
from datasets import load_dataset

# STEP 3️⃣ : Load multiple summarization models
# You can try different pre-trained models here
bart_model = pipeline("summarization", model="facebook/bart-large-cnn")
t5_model = pipeline("summarization", model="t5-base")
pegasus_model = pipeline("summarization", model="google/pegasus-xsum")

# STEP 4️⃣ : Define summarization functions
def summarize_text(model_name, text, min_len, max_len):
    """
    Summarize input text using the selected model.
    """
    if model_name == "BART (facebook/bart-large-cnn)":
        model = bart_model
    elif model_name == "T5 (t5-base)":
        model = t5_model
        text = "summarize: " + text  # T5 requires prefix
    elif model_name == "Pegasus (google/pegasus-xsum)":
        model = pegasus_model
    else:
        return "⚠️ Invalid model selection."

    summary = model(text, max_length=max_len, min_length=min_len, do_sample=False)
    return summary[0]['summary_text']

# STEP 5️⃣ : Create a function to wrap and display long text
def wrap_text(text, width=80):
    return textwrap.fill(text, width=width)

# STEP 6️⃣ : Example text for testing
example_text = """
Artificial Intelligence (AI) has revolutionized the world of technology by enabling
machines to think, learn, and act like humans. From natural language processing
to computer vision, AI applications have transformed industries across the globe.
AI-powered tools automate repetitive tasks, improve decision-making, and provide
data-driven insights. However, AI also raises ethical concerns related to privacy,
bias, and employment. Therefore, developing responsible AI systems that balance
innovation and human values is essential for a sustainable future.
"""

# STEP 7️⃣ : Create a Gradio Interface for interactivity
def generate_summary_interface(text, model_choice, min_length, max_length):
    summary = summarize_text(model_choice, text, min_length, max_length)
    return wrap_text(summary, 80)

# Gradio UI Setup
interface = gr.Interface(
    fn=generate_summary_interface,
    inputs=[
        gr.Textbox(lines=10, placeholder="📝 Enter or paste a lengthy article here...", label="Input Text"),
        gr.Radio(
            ["BART (facebook/bart-large-cnn)",
             "T5 (t5-base)",
             "Pegasus (google/pegasus-xsum)"],
            label="Select NLP Model",
            value="BART (facebook/bart-large-cnn)"
        ),
        gr.Slider(20, 100, value=30, step=5, label="Minimum Summary Length"),
        gr.Slider(50, 300, value=100, step=10, label="Maximum Summary Length")
    ],
    outputs=gr.Textbox(label="📘 Generated Summary"),
    title="🧠 TEXT SUMMARIZATION TOOL",
    description="This tool summarizes lengthy articles using state-of-the-art NLP models like BART, T5, and Pegasus. Developed using Hugging Face Transformers."
)

# STEP 8️⃣ : Launch the app
interface.launch(debug=True, share=True)

# STEP 9️⃣ : BONUS — Summarize an article from the CNN/DailyMail dataset (optional)
dataset = load_dataset("cnn_dailymail", "3.0.0", split="test[:1%]")
sample_article = dataset[0]['article']

print("📰 ORIGINAL ARTICLE:\n", wrap_text(sample_article[:1500]))
print("\n\n📘 SUMMARY (using BART):\n", wrap_text(summarize_text("BART (facebook/bart-large-cnn)", sample_article, 50, 150)))
