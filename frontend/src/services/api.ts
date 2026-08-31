import type { PredictionResponse } from "../types";

const API_URL = import.meta.env.VITE_API_URL;

export async function predictBreed(
  image: File,
  animal: "cat" | "bird"
): Promise<PredictionResponse> {
  const formData = new FormData();

  formData.append("file", image);

  const response = await fetch(
    `${API_URL}/predict?animal=${animal}`,
    {
      method: "POST",
      body: formData,
    }
  );

  if (!response.ok) {
    throw new Error("Prediction failed");
  }

  return response.json();
}