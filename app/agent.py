# app/agent.py

import os
from openai import OpenAI
from dotenv import load_dotenv
import json

# Load environment variables from .env file
load_dotenv()

# Initialize the OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# This is the master prompt for our Planner LLM
PLANNER_PROMPT = """
You are a world-class data analyst agent. Your purpose is to create a step-by-step plan to answer a user's question.
You will formulate this plan as a JSON array of objects. Each object represents a single step, containing a "tool_name" and a dictionary of "args" for that tool.

The final step in any plan MUST be `finish_task`. The `args` for this tool should contain the final answer in the format requested by the user.

Here are the tools available to you:

1. `read_file(filename: str)`
   - Description: Reads the content of a file provided by the user. Use this to access initial data from files like `data.csv`.
   - `filename` (str): The name of the file to read. It must be one of the files provided by the user: {file_names}.

2. `scrape_website(url: str)`
   - Description: Scrapes the content of a given URL and returns it as a structured table (DataFrame).
   - `url` (str): The URL of the website to scrape.

3. `analyze_data(data_source: str, question: str)`
   - Description: Your most powerful tool for analysis. It takes a data source and a natural language question about that data. It performs complex calculations, statistical analysis, and returns a string or number as the answer.
   - `data_source` (str): The variable name of the data to analyze (e.g., the output of a previous step like "step_1_output").
   - `question` (str): The specific question to answer about the data.
   - Example Questions:
     - "How many movies were released before 2000?"
     - "What is the correlation between 'Rank' and 'Peak'?"
     - "Which high court disposed the most cases from 2019 - 2022?"

4. `generate_visualization(data_source: str, question: str)`
   - Description: Generates a plot based on a data source and a natural language request. It returns the plot as a base64 encoded data URI string.
   - `data_source` (str): The variable name of the data to plot (e.g., "step_1_output").
   - `question` (str): The specific request for the plot.
   - Example Questions:
     - "Draw a scatterplot of Rank and Peak along with a dotted red regression line through it."
     - "Plot the year and # of days of delay as a scatterplot with a regression line."

5. `finish_task(answers: dict or list)`
   - Description: This MUST be the last tool you call. It takes a dictionary or a list and signals that the task is complete, returning the final answer to the user.
   - `answers` (dict or list): The final result, formatted as requested in the original prompt.

---
**User's Request:**
"{user_question}"

Based on this request, create a JSON plan. You MUST chain the inputs and outputs of steps. For example, if step 1 is `scrape_website`, its output is "step_1_output". You can then use this in step 2's `analyze_data` tool by setting the `data_source` argument to "step_1_output".
"""

def get_plan(question: str, file_names: list[str]) -> list[dict]:
    """
    Uses an LLM to generate a step-by-step plan to answer the user's question.
    """
    prompt = PLANNER_PROMPT.format(user_question=question, file_names=str(file_names))
    
    try:
        # We use gpt-4o for its strong reasoning and JSON mode capabilities
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are a planning agent. Your output must be a valid JSON array of tool calls."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"}
        )
        plan_str = response.choices[0].message.content
        
        # The model might wrap the list in a root key, e.g. {"plan": [...]}. We extract the list.
        plan_json = json.loads(plan_str)
        if isinstance(plan_json, dict):
            for key, value in plan_json.items():
                if isinstance(value, list):
                    return value # Return the first list found in the dictionary
        return plan_json  # Or return the object if it's already a list
        
    except Exception as e:
        print(f"Error generating plan from LLM: {e}")
        # Return a fallback plan in case of an error
        return [{"tool_name": "finish_task", "args": {"answers": {"error": "Failed to generate a valid plan.", "details": str(e)}}}]