# app/tools.py

import pandas as pd
import duckdb
import requests
from bs4 import BeautifulSoup
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
from openai import OpenAI
import os

# Initialize client for tools that use LLMs internally
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def read_file(filename: str, file_content: bytes) -> pd.DataFrame:
    """Reads user-uploaded file content and loads it into a pandas DataFrame."""
    print(f"Reading file: {filename}")
    try:
        if filename.endswith('.csv'):
            df = pd.read_csv(io.BytesIO(file_content))
        # Add other file types like .xlsx if needed
        # elif filename.endswith('.xlsx'):
        #     df = pd.read_excel(io.BytesIO(file_content))
        else:
            raise ValueError(f"Unsupported file type: {filename}")
        print(f"Successfully loaded '{filename}' into a DataFrame.")
        return df
    except Exception as e:
        raise RuntimeError(f"Error reading file {filename}: {e}")

def scrape_website(url: str) -> pd.DataFrame:
    """Scrapes a website and attempts to extract the main table into a DataFrame."""
    print(f"Scraping website: {url}")
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3'}
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'lxml')
        # This heuristic finds the most prominent table, common on Wikipedia
        table = soup.find('table', {'class': 'wikitable'})
        if table:
            df = pd.read_html(io.StringIO(str(table)))[0]
            print("Successfully scraped and parsed table from website.")
            return df
        else:
            raise RuntimeError("No wikitable found on the page.")
    except Exception as e:
        raise RuntimeError(f"Could not scrape or parse data from {url}. Error: {e}")

def _execute_analysis_code(df: pd.DataFrame, code: str) -> any:
    """A sandboxed environment to execute LLM-generated analysis code."""
    # Setup execution environment with pandas, duckdb, and the dataframe
    local_vars = {'df': df, 'pd': pd, 'duckdb': duckdb}
    
    # Establish a DuckDB connection to query the pandas DataFrame using SQL
    con = duckdb.connect(database=':memory:', read_only=False)
    con.register('df', df)
    local_vars['con'] = con
    
    # Execute the generated code
    exec(code, {"__builtins__": {}}, local_vars)
    
    # Return the value of the 'result' variable set by the executed code
    return local_vars.get('result')

def analyze_data(data_source: pd.DataFrame, question: str) -> any:
    """Uses an LLM to generate and execute Python/SQL code for data analysis."""
    print(f"Analyzing data for question: {question}")
    
    prompt = f"""
You are an expert Python data analyst. You are given a pandas DataFrame named `df`.
Your task is to write a short Python script to answer the following question.

Question: "{question}"

The DataFrame `df` has the following columns: {list(data_source.columns)}
Here are its first 5 rows for context:
{data_source.head().to_string()}

Your script MUST:
1. Use the pandas DataFrame `df` or the DuckDB connection `con` to query `df`.
2. Store the final answer (and only the final answer) in a variable named `result`.
3. The script must be a single block of code, without any markdown formatting.

Example for calculating correlation:
`result = df['col1'].corr(df['col2'])`

Example for counting items:
`result = df[df['year'] < 2000].shape[0]`

Example using DuckDB for complex filtering:
`result = con.execute("SELECT title FROM df WHERE worldwide_gross > 1500000000 ORDER BY year ASC LIMIT 1").fetchone()[0]`

Now, write the Python code to find the answer.
"""
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    code_to_execute = response.choices[0].message.content.strip().replace("```python", "").replace("```", "")
    print(f"--- Generated Analysis Code ---\n{code_to_execute}\n-----------------------------")

    return _execute_analysis_code(data_source, code_to_execute)

def generate_visualization(data_source: pd.DataFrame, question: str) -> str:
    """Uses an LLM to generate plotting code and returns a base64 data URI."""
    print(f"Generating visualization for question: {question}")

    prompt = f"""
You are an expert Python data visualization specialist. You are given a pandas DataFrame named `df`.
Your task is to write a short Python script using Matplotlib/Seaborn to generate a plot that answers the following question.

Question: "{question}"

The DataFrame `df` has these columns: {list(data_source.columns)}
Here are its first 5 rows:
{data_source.head().to_string()}

Your script MUST:
1. Use the pandas DataFrame `df`.
2. Generate a single plot using Matplotlib or Seaborn.
3. DO NOT call `plt.show()`. The final plot object must be available in a variable named `fig`.
4. Ensure axes are clearly labeled.

Example for a scatter plot with a regression line:
'''python
import matplotlib.pyplot as plt
import seaborn as sns
plt.style.use('seaborn-v0_8-whitegrid')
fig, ax = plt.subplots(figsize=(8, 5))
# Pre-process data if needed, e.g., converting columns to numeric
df['Rank'] = pd.to_numeric(df['Rank'], errors='coerce')
df['Peak'] = pd.to_numeric(df['Peak'], errors='coerce')
sns.regplot(data=df, x='Rank', y='Peak', ax=ax, scatter_kws={{'alpha':0.6}}, line_kws={{'color':'red', 'linestyle':'--'}})
ax.set_title('Rank vs. Peak')
ax.set_xlabel('Rank')
ax.set_ylabel('Peak')
'''

Now, write the Python code to generate the plot. It must start with `import` statements and end with the `fig` or `ax` object ready.
"""
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    code_to_execute = response.choices[0].message.content.strip().replace("```python", "").replace("```", "")
    print(f"--- Generated Plotting Code ---\n{code_to_execute}\n---------------------------")

    # Execute the plotting code
    local_vars = {'df': data_source, 'pd': pd, 'sns': sns, 'plt': plt}
    exec(code_to_execute, {"__builtins__": {}}, local_vars)
    fig = local_vars.get('fig', plt.gcf())

    # Convert plot to base64 data URI
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=90)
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    
    data_uri = f"data:image/png;base64,{img_str}"

    # Enforce size constraint from the problem description
    if len(data_uri) > 100000:
        print("Initial PNG is too large, compressing to JPEG...")
        buf = io.BytesIO()
        fig.savefig(buf, format='jpeg', bbox_inches='tight', dpi=75, quality=85)
        buf.seek(0)
        img_str = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)
        data_uri = f"data:image/jpeg;base64,{img_str}"

    return data_uri

def finish_task(answers: dict or list) -> dict or list:
    """A simple pass-through function to signal the end of the plan."""
    print("Plan finished. Returning final answer.")
    return answers