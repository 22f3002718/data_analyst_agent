# app/main.py

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import JSONResponse
import time
from typing import List, Dict, Any

# Import our agent and tools
from . import agent
from . import tools

app = FastAPI(
    title="Data Analyst Agent API",
    description="An API that uses LLMs to analyze and visualize data.",
)

# A mapping from tool names in the plan to the actual Python functions
AVAILABLE_TOOLS = {
    "read_file": tools.read_file,
    "scrape_website": tools.scrape_website,
    "analyze_data": tools.analyze_data,
    "generate_visualization": tools.generate_visualization,
    "finish_task": tools.finish_task,
}

@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Middleware to add a timer and handle timeouts."""
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    return response

@app.post(
    "/api/",
    summary="Execute a data analysis task",
    description="Upload a questions.txt file and optional data files to perform analysis."
)
async def data_analysis_agent(
    # The 'questions.txt' file is mandatory and is mapped from the form field to this argument
    questions_file: UploadFile = File(..., alias="questions.txt"),
    # Other files are optional and will be in this list
    files: List[UploadFile] = File(...) 
):
    try:
        # Process all uploaded files into a dictionary for easy access
        all_files = {f.filename: await f.read() for f in files}
        all_files[questions_file.filename] = await questions_file.read()
        
        question_content = all_files['questions.txt'].decode('utf-8')
        file_names = list(all_files.keys())

        # 1. Get the step-by-step plan from the agent's "brain"
        plan = agent.get_plan(question_content, file_names)
        print(f"--- Agent Plan ---\n{plan}\n------------------")

        # 2. Execute the plan step-by-step
        execution_context: Dict[str, Any] = {}
        for i, step in enumerate(plan):
            tool_name = step.get("tool_name")
            args = step.get("args", {})
            step_output_key = f"step_{i+1}_output"
            
            if tool_name not in AVAILABLE_TOOLS:
                raise HTTPException(status_code=400, detail=f"Error: Tool '{tool_name}' not found.")

            print(f"Executing Step {i+1}: {tool_name} with args {args}")

            # Substitute arguments with outputs from previous steps
            for key, value in args.items():
                if isinstance(value, str) and value.startswith("step_") and value.endswith("_output"):
                    if value not in execution_context:
                         raise HTTPException(status_code=400, detail=f"Error: Could not find output for '{value}' in context.")
                    args[key] = execution_context[value]
            
            # Execute the tool function
            tool_function = AVAILABLE_TOOLS[tool_name]
            
            # Special handling for read_file to pass content
            if tool_name == "read_file":
                filename = args.get("filename")
                if filename in all_files:
                    args['file_content'] = all_files[filename]
                else:
                    raise HTTPException(status_code=400, detail=f"Error: File '{filename}' was not uploaded.")

            output = tool_function(**args)
            
            # If the plan is finished, return the result immediately
            if tool_name == "finish_task":
                return JSONResponse(content=output)

            # Store the output of the current step for subsequent steps
            execution_context[step_output_key] = output
            
            # Log a snippet of the output for debugging
            output_repr = repr(output)
            print(f"Step {i+1} Output ({step_output_key}): {output_repr[:250]}...")

        # If the plan completes without a 'finish_task' step, return an error
        raise HTTPException(status_code=500, detail="The agent's plan did not produce a final answer.")

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")

@app.get("/", summary="Health Check")
def read_root():
    """A simple endpoint to confirm that the server is running."""
    return {"message": "Data Analyst Agent is running."}