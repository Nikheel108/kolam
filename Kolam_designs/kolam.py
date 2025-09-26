import os
import json
import google.generativeai as genai
from PIL import Image
from dotenv import load_dotenv
import turtle # Using turtle for drawing

# --- 1. Configuration ---
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("Google API key not found. Make sure it's in your .env file.")
genai.configure(api_key=api_key)

# --- 2. The Detailed Prompt for the AI ---
# This prompt asks the AI to return structured JSON data for drawing.
JSON_PROMPT = """
Analyze the provided Kolam image and output a single JSON object with the following keys:

1. "design_principles": An object containing a brief analysis. Include keys like "name", "symmetry_type", and a "description".
2. "dot_grid": An object with "rows" and "cols" for the dot grid.
3. "drawing_instructions": An array of objects for drawing. Each object must have:
   - A "type" key with the value "line_path".
   - A "points" key with an array of [x, y] coordinates.
   - For curves, provide enough intermediate fractional points for a smooth line. The top-left dot is [0, 0].

Example for points: [[1.0, 0.0], [1.1, 0.2], [1.3, 0.4], [1.5, 0.5], [1.7, 0.4], [1.9, 0.2], [2.0, 0.0]]

Please provide ONLY the raw JSON object and nothing else.
"""


# --- 3. Analysis Function ---
def get_kolam_json_data(image_path: str, prompt: str):
    """
    Analyzes a Kolam image using Gemini and returns structured JSON data.
    """
    print("Analyzing Kolam image with Gemini...")
    try:
        img = Image.open(image_path)
    except FileNotFoundError:
        print(f"Error: Image file not found at '{image_path}'")
        return None

    model = genai.GenerativeModel('gemini-2.5-flash')
    
    try:
        response = model.generate_content([prompt, img])
        
        # Clean the response to ensure it's valid JSON
        cleaned_text = response.text.strip().replace('```json', '').replace('```', '')
        
        # Parse the cleaned text into a Python dictionary
        return json.loads(cleaned_text)

    except Exception as e:
        print(f"An error occurred during API call or JSON parsing: {e}")
        return None

# --- 4. Recreation Function ---
def recreate_kolam_from_json(kolam_data):
    """
    Draws the Kolam using turtle graphics based on the structured JSON data.
    """
    principles = kolam_data.get('design_principles', {})
    grid = kolam_data.get('dot_grid', {})
    instructions = kolam_data.get('drawing_instructions', [])
    
    rows = grid.get('rows', 5)
    cols = grid.get('cols', 5)
    
    print("\n--- Kolam Design Principles ---")
    print(f"Name: {principles.get('name', 'N/A')}")
    print(f"Symmetry: {principles.get('symmetry_type', 'N/A')}")
    print(f"Description: {principles.get('description', 'N/A')}")
    print("-----------------------------\n")

    # Setup the drawing canvas
    cell_size = 60
    padding = 50
    width = cols * cell_size + 2 * padding
    height = rows * cell_size + 2 * padding

    screen = turtle.Screen()
    screen.setup(width, height)
    screen.title("Kolam Recreation")
    screen.setworldcoordinates(-padding, height - padding, width - padding, -padding)

    artist = turtle.Turtle()
    artist.speed(0)  # Fastest speed
    artist.hideturtle()

    # Draw the dot grid
    artist.penup()
    artist.color("gray")
    for r in range(rows):
        for c in range(cols):
            artist.goto(c * cell_size, r * cell_size)
            artist.dot(6)

    # Draw the Kolam lines
    artist.color("blue")
    artist.pensize(2.5)
    
    for instruction in instructions:
        if instruction.get('type') == 'line_path':
            points = instruction.get('points', [])
            if not points:
                continue
            
            start_point = points[0]
            artist.penup()
            artist.goto(start_point[0] * cell_size, start_point[1] * cell_size)
            
            artist.pendown()
            for point in points[1:]:
                artist.goto(point[0] * cell_size, point[1] * cell_size)

    print("Recreation complete. Click the window to close.")
    screen.exitonclick()

# --- 5. Main Execution ---
if __name__ == "__main__":
    
    kolam_images = [
        "h2.jpg",
        "hello.jpg",
        "kolam3.jpg",
        "my_kolam-2.jpg",
        "my_kolam_3.jpg"
    ] 

    print(kolam_images)
    idx = int(input("enter: "))
    
    image_file_path = kolam_images[idx-1]  # Make sure this image exists
    
    kolam_json_data = get_kolam_json_data(image_file_path, JSON_PROMPT)
    
    if kolam_json_data:
        recreate_kolam_from_json(kolam_json_data)
    else:
        print("Failed to get Kolam data. Exiting.")