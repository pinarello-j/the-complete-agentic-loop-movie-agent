import os
import json
import requests
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

# Initialize OpenAI client will happen inside main

BASE_URL = "https://nomad-movies.nomadcoders.workers.dev"

def get_popular_movies():
    """Fetch popular movies"""
    response = requests.get(f"{BASE_URL}/movies")
    response.raise_for_status()
    # To avoid overwhelming token limits, return a subset or just a list of {id, title}
    data = response.json()
    # The API might paginate or return a large list, let's limit it to save tokens if necessary
    movies = [{"id": m["id"], "title": m["title"]} for m in data[:10]] if isinstance(data, list) else data
    return {"results": movies}

def get_movie_details(movie_id):
    """Fetch movie details by ID"""
    response = requests.get(f"{BASE_URL}/movies/{movie_id}")
    response.raise_for_status()
    return response.json()

def get_similar_movies(movie_id):
    """Fetch similar movies by ID"""
    response = requests.get(f"{BASE_URL}/movies/{movie_id}/similar")
    response.raise_for_status()
    data = response.json()
    movies = [{"id": m["id"], "title": m["title"]} for m in data[:10]] if isinstance(data, list) else data
    return {"results": movies}

# Define the tools available to the OpenAI model
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_popular_movies",
            "description": "Get a list of currently popular movies.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_movie_details",
            "description": "Get detailed information about a specific movie by its ID, such as director, release year, plot summary, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "movie_id": {
                        "type": "integer",
                        "description": "The unique ID of the movie."
                    }
                },
                "required": ["movie_id"],
                "additionalProperties": False,
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_similar_movies",
            "description": "Get a list of similar movies based on a specific movie ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "movie_id": {
                        "type": "integer",
                        "description": "The unique ID of the movie."
                    }
                },
                "required": ["movie_id"],
                "additionalProperties": False,
            }
        }
    }
]

def main():
    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found. Please create a .env file with your API key.")
        return

    # Initialize OpenAI client
    # Ensure OPENAI_API_KEY is set in your environment or .env file
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    print("Welcome to the Movie Agent! Type 'exit' or 'quit' to quit.")
    
    # Initialize conversational memory with the system prompt
    messages = [
        {
            "role": "system", 
            "content": (
                "You are a helpful and knowledgeable movie expert assistant. "
                "You can look up currently popular movies, fetch specific movie details, and find similar movies. "
                "Use the provided tools when necessary to retrieve up-to-date and accurate information. "
                "Always try to provide the ID of the movie when listing popular or similar movies. "
                "When calling tools, the script will output the call format automatically. "
                "Please respond in Korean since the user is speaking Korean."
            )
        }
    ]
    
    while True:
        try:
            user_input = input("\nUser: ")
        except (KeyboardInterrupt, EOFError):
            break
            
        if user_input.lower() in ["exit", "quit"]:
            break
            
        # Add user's message to memory
        messages.append({"role": "user", "content": user_input})
        
        while True:
            # Step 1: Call the model with tools
            try:
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=messages,
                    tools=tools
                )
            except Exception as e:
                print(f"Agent: [Error communicating with OpenAI: {e}]")
                break
                
            response_message = response.choices[0].message
            # Step 2: Add model's response (or tool call) to memory
            messages.append(response_message)
            
            # Step 3: Check if model wants to call a tool
            if response_message.tool_calls:
                for tool_call in response_message.tool_calls:
                    function_name = tool_call.function.name
                    try:
                        function_args = json.loads(tool_call.function.arguments)
                        
                        # Format the arguments for logging like in the requirement: [get_movie_details(693134) 호출]
                        args_str = ", ".join(str(v) for v in function_args.values())
                        if not args_str and function_name == "get_popular_movies":
                            args_str = ""
                        
                        print(f"Agent: [{function_name}({args_str}) 호출]")
                        
                        # Call the corresponding API function
                        if function_name == "get_popular_movies":
                            function_response = get_popular_movies()
                        elif function_name == "get_movie_details":
                            function_response = get_movie_details(function_args.get("movie_id"))
                        elif function_name == "get_similar_movies":
                            function_response = get_similar_movies(function_args.get("movie_id"))
                        else:
                            function_response = {"error": "Unknown function tool called."}
                            
                    except Exception as e:
                        function_response = {"error": f"Error executing {function_name}: {str(e)}"}
                    
                    # Step 4: Add tool result back to memory
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": function_name,
                        "content": json.dumps(function_response, ensure_ascii=False)
                    })
            else:
                # Step 5: Stop condition met, print final textual response and exit inner loop
                print(f"Agent: {response_message.content}")
                break

if __name__ == "__main__":
    main()
