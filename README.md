# MedAssist: Medical Insurance Cost Prediction with ML, RAG and MCP

An end-to-end AI engineering project that predicts medical insurance costs
and exposes the model to AI agents through the Model Context Protocol (MCP).

## Features
- ML model: Linear Regression pipeline with one-hot encoding, test R² 0.78, adjusted R² 0.77 (train.py)
- REST API with FastAPI (main.py, app.py)
- RAG pipeline with a Chroma vector store (rag.py)
- MCP server with two tools: predict_insurance_cost and search_insurance_policy (server.py)
- LangGraph agent that uses both capabilities (medassist.ipynb)

## Tech Stack
Python, scikit-learn, Pandas, FastAPI, ChromaDB, LangChain, MCP

## Run
    pip install -r requirements.txt
    Create a .env file containing GROQ_API_KEY=your_key
    python rag.py      (run once to build the index)
    python server.py

## Example
Input: age 40, female, BMI 30, 2 children, smoker, southeast
Output: Predicted cost: $32,304.41

## Author
Tahir Ullah, BS Computer Science, Islamia College and University Peshawar
