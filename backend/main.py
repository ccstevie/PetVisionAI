from fastapi import FastAPI

app = FastAPI()


@app.get("/")
def root():
    return {"message": "PetVisionAI API is running!"}