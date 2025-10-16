
from google import genai
from google.genai import types
import config

client = genai.Client(api_key=config.API_KEY)

def generate_response(prompt, temperature=0.3):
    try:
        contents = [types.Content(role="user", parts = [types.Part.from_text(prompt)])]

        config_param = types.GenerateContentConfig(temperature=temperature)
        response = client.generate_content(
            model="gemini-2.0-flash", contents=contents, config=config_param
        )
        return response.text
    except Exception as e:
        return f"Error {str(e)}"

def run_activity():
    print("\n=== Zero-Shot, One-Shot, and Few-Shot Learning Activity ===\n")
    print("In this activity, we will explore three different learning approaches using AI: zero-shot, one-shot, and few-shot learning.\n")

    category = input("Enter a category (e.g., animal, food, city): ")
    item = input(f"Enter a specific {category} to classify: ")
    print("\n--- Part 1: Zero-Shot Learning ---")
    zero_shot = f"Is {item} a {category}? Answer with 'Yes' or 'No'."
    print("Prompt:", zero_shot)
    print("AI Response:", generate_response(zero_shot))

    print("\n--- Part 2: One-Shot Learning ---")
    one_shot = f""""determine if the item belongs to the category.\n
    Example: 
    category: fruit
    item: apple
    Answer: Yes Apple is a fruit.\n
    Now you try: 

    category: {category}
    item: {item} 
    Answer:"""
    print(f"response: {generate_response(one_shot)}")

    print("\n--- Part 3: Few-Shot Learning ---")
    few_shot = f""""determine if the item belongs to the category.\nExample 1:

    Category: fruit

    Item: apple

    Answer: Yes, apple is a fruit.

    Example 2:

    Category: fruit

    Item: carrot

    Answer: No, carrot is not a fruit. It's a vegetable.

    Example 3:

    Category: vehicle

    Item: bicycle

    Answer: Yes, bicycle is a vehicle.

    Now you try:

    Category: {category}

    Item: {item}

    Answer:"""

    print(f"Response: {generate_response(few_shot)}")


    print("\n--- CREATIVE FEW-SHOT EXAMPLE ---")

    creative_prompt = f"""Write a one-sentence story about the given word.

    Example 1:

    Word: moon

    Story: The moon winked at the lovers as they shared their first kiss.

    Example 2:

    Word: computer

    Story: The computer sighed as another cup of coffee was spilled on its keyboard.

    Word: {item}
    Story:"""

    print(f"Response: {generate_response(creative_prompt, temperature=0.7)}")


    print("\n--- REFLECTION QUESTIONS ---")
    print("1. How did the responses differ between zero-shot, one-shot, and few-shot approaches?")
    print("2. Which approach gave the most helpful or accurate response?")
    print("3. How did the examples in the few-shot prompt influence the model's output?")

if __name__ == "__main__":
    run_activity()
