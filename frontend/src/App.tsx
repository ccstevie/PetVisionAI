import { useEffect, useState } from "react";
import ImageUploader from "./components/ImageUploader";
import PredictionResult from "./components/PredictionResult";
import { predictBreed } from "./services/api";
import type { PredictionResponse } from "./types";
import "./App.css";

type Animal = "cat" | "bird";

function App() {
  const [animal, setAnimal] = useState<Animal>("cat");
  const [selectedImage, setSelectedImage] = useState<File | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [imagePreview, setImagePreview] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedImage) {
      setImagePreview(null);
      return;
    }

    const url = URL.createObjectURL(selectedImage);
    setImagePreview(url);

    return () => {
      URL.revokeObjectURL(url);
    };
  }, [selectedImage]);

  const handleAnimalChange = (newAnimal: Animal) => {
    setAnimal(newAnimal);
    setSelectedImage(null);
    setPrediction(null);
    setError(null);
  };

  const handleImageSelected = (file: File) => {
    setSelectedImage(file);
    setPrediction(null);
    setError(null);
  };

  const handlePredict = async () => {
    if (!selectedImage) {
      return;
    }

    setLoading(true);
    setError(null);
    setPrediction(null);

    try {
      const result = await predictBreed(selectedImage, animal);
      setPrediction(result);
    } catch (err) {
      console.error("Prediction error:", err);

      setError("Something went wrong while analyzing the image.");
    } finally {
      setLoading(false);
    }
  };

  const animalLabel = animal === "cat" ? "Cat" : "Bird";

  return (
    <main className="app">
      <header className="header">
        <h1>🐾 PetVisionAI</h1>
        <p>Identify your pet with AI</p>
      </header>

      <div className="container">
        <div className="animal-selector">
          <button
            type="button"
            className={animal === "cat" ? "animal-button active" : "animal-button"}
            onClick={() => handleAnimalChange("cat")}
          >
            🐱 Cat
          </button>

          <button
            type="button"
            className={animal === "bird" ? "animal-button active" : "animal-button"}
            onClick={() => handleAnimalChange("bird")}
          >
            🐦 Bird
          </button>
        </div>

        <ImageUploader
          animal={animal}
          onImageSelected={handleImageSelected}
        />

        {selectedImage && imagePreview && (
          <div className="preview-section">
            <img
              className="image-preview"
              src={imagePreview}
              alt={`Selected ${animal}`}
            />

            <p className="filename">{selectedImage.name}</p>

            <button
              className="predict-button"
              onClick={handlePredict}
              disabled={loading}
            >
              {loading ? "Analyzing..." : `Identify ${animalLabel}`}
            </button>
          </div>
        )}

        {error && <p>{error}</p>}

        {prediction && <PredictionResult result={prediction} />}
      </div>
    </main>
  );
}

export default App;
