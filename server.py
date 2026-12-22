
from pathlib import Path

import joblib, pandas as pd
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("insurance")
model = joblib.load(Path(__file__).parent / "model.joblib")

@mcp.tool()
def predict_insurance_cost(age: int, sex: str, bmi: float, children: int,
                           smoker: str, region: str) -> str:
    """Predict yearly medical insurance cost. sex: male/female, smoker: yes/no,
    region: northeast/northwest/southeast/southwest."""
    row = pd.DataFrame([{"age": age, "sex": sex, "bmi": bmi,
                         "children": children, "smoker": smoker, "region": region}])
    return f"Predicted cost: ${float(model.predict(row)[0]):,.2f}"

@mcp.tool()
def search_insurance_policy(question: str) -> str:
    """Answer a question using the insurance policy document."""
    from rag import search_policy  # loaded only when needed
    return search_policy(question)

if __name__ == "__main__":
    mcp.run(transport="streamable-http")
