# MedAssist: Medical Insurance Cost Prediction with ML, RAG and MCP

An end-to-end AI engineering project that predicts medical insurance costs
and exposes the model to AI agents through the Model Context Protocol (MCP).

## Features
- ML model: Linear Regression pipeline (~0.80 adjusted R²) with feature engineering and feature selection (train.py)
- REST API with FastAPI (main.py, app.py)
- RAG pipeline with a Chroma vector store (rag.py)
- MCP server exposing the model as a tool, predict_insurance_cost (server.py)

## Tech Stack
Python, scikit-learn, Pandas, FastAPI, ChromaDB, LangChain, MCP

## Run
    pip install -r requirements.txt
    python server.py

## Example
Input: age 40, female, BMI 30, 2 children, smoker, southeast
Output: Predicted cost: $32,304.41

## Author
Tahir Ullah, BS Computer Science, Islamia College and University Peshawar
