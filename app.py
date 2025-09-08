# Import libraries
import gradio as gr
import pandas as pd
import os
import json
from PIL import Image

from openai import OpenAI
from pyairtable import Table

import base64 #use base64 module to encode image bytes

# DataFrame to store extracted receipts
receipts_df = pd.DataFrame(columns=["Date", "Vendor Name", "Total Amount", "Currency"])

prompt = """
You are a receipt parser. 
Extract the following fields from the receipt image:

- Date (format: YYYY-MM-DD)
- Vendor Name
- Total Amount (number only)
- Currency (3-letter code)

Return the response **strictly in JSON** like:

{
  "Date": "YYYY-MM-DD",
  "Vendor Name": "string",
  "Total Amount": 0,
  "Currency": "USD"
}

Do not add any extra text.
"""

# Functions
def analyze_receipt(image_path, client):
    img = Image.open(image_path)
    format = img.format.lower()  # png, jpeg, jpg, etc.

    with open(image_path, "rb") as f:
        b64_image = base64.b64encode(f.read()).decode("utf-8")

    image_data_uri = f"data:image/{format};base64,{b64_image}"

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a receipt parser."},
            {"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image_data_uri}}
            ]}
        ],
        temperature=0
    )

    try:
        data = json.loads(response.choices[0].message.content)
    except Exception:
        data = {
            "Vendor Name": None,
            "Bill Number": None,
            "Date": None,
            "Total Amount": None,
            "Currency": None,
        }

    return data

def process_receipt(image, openai_key):
    global receipts_df

    image_path = "temp_receipt.png"
    image.save(image_path)

    # Initialize GPT client with user key
    client = OpenAI(api_key=openai_key)

    data = analyze_receipt(image_path, client)
    receipts_df = pd.concat([receipts_df, pd.DataFrame([data])], ignore_index=True)

    return receipts_df

def show_dataframe():
  return receipts_df

def save_to_airtable(airtable_key, airtable_base, airtable_table):
    table = Table(airtable_key, airtable_base, airtable_table)
    for _, row in receipts_df.iterrows():
        record = row.dropna().to_dict()
        table.create(record)
    return "Saved to Airtable successfully!"

def clear_local_table():
    global receipts_df
    receipts_df = pd.DataFrame(columns=["Date", "Vendor Name", "Total Amount", "Currency"])
    return receipts_df

# Gradio UI

css="""
.gradio-container {
  background-color: #f0f4f8;
  padding: 20px;
  font-family: 'Segoe UI', sans-serif;
}
"""
with open("./instructions.md", "r") as f:
    instructions = f.read()

def build_ui():
  with gr.Blocks(css=css) as demo:
    gr.Markdown("# 🧾 Receipt Analyzer (GPT‑4o-mini + Airtable)")
    gr.Markdown(instructions)


    with gr.Row():
      openai_key_input = gr.Textbox(label="🔑 OpenAI API Key", type="password")
      airtable_key_input = gr.Textbox(label="🔑 Airtable API Key", type="password")
      airtable_base_input = gr.Textbox(label="📦 Airtable Base ID")
      airtable_table_input = gr.Textbox(label="📄 Airtable Table Name")

    with gr.Row():
      image_input = gr.Image(type="pil", label="Upload Receipt")
    with gr.Row():
      analyze_btn = gr.Button("Analyze Receipt")
      save_btn = gr.Button("Save to Airtable")
      show_btn = gr.Button("Show Data")
      clear_local_btn = gr.Button("Clear Table")

    output_df = gr.Dataframe(label="Extracted Receipts", interactive=False)
    status = gr.Textbox(label="Status", interactive=False)
    
    analyze_btn.click(
    fn=process_receipt,
    inputs=[image_input, openai_key_input],
    outputs=output_df
    )

    save_btn.click(
    fn=save_to_airtable,
    inputs=[airtable_key_input, airtable_base_input, airtable_table_input],
    outputs=status
    )


    show_btn.click(fn=show_dataframe, inputs=None, outputs=output_df)
    clear_local_btn.click(fn=clear_local_table, inputs=None, outputs=output_df)

  return demo

# Main
  
if __name__ == "__main__":
  demo = build_ui()
  demo.launch()