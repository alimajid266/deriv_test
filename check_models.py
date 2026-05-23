from google import genai

GEMINI_API_KEY = "AIzaSyCqSDvUmm5VT6DZ76sn1HofVP17tmgCVY4"   # paste your key

client = genai.Client(api_key=GEMINI_API_KEY)

for model in client.models.list():
    print(model.name)